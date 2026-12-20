"""Opt-in TCP execution for the existing viewer; no change to default Joint runs.

Native HF/Placo IK runs in its isolated environment. The viewer owns simulation
time and validates the resulting joint path before env.step(). No object input
is sent to IK or the neural model. Failed commands stop, without clipping.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .contract import JOINTS
from .tcp_contract import URDFKinematics, PolicyTCPAdapter, ARM_JOINTS
from .training.analyze_tcp_ik import policy_adapter_settings
from .training.action_space import load_frozen_protocol
from .training.evidence import digest

URDF = Path('assets/planning/so101_physx/so101.urdf')


class IKClient:
    def __init__(self, path):
        from multiprocessing.connection import Client
        from .bridge_protocol import AUTHKEY
        self.connection = Client(str(path), family='AF_UNIX', authkey=AUTHKEY)
        self.closed = False
    def request(self, command, **kwargs):
        self.connection.send(dict(command=command, **kwargs))
        if not self.connection.poll(2.):
            self.connection.close(); self.closed = True
            raise TimeoutError('IK RPC timeout; no physics step executed')
        result = self.connection.recv()
        if result.get('error'): raise RuntimeError(result['error'])
        return result
    def close(self):
        if not self.closed:
            try: self.request('close')
            finally: self.connection.close(); self.closed=True


def validate_live_contract(contract):
    state = contract['state']; action = contract['action']
    if (contract['fps'] != 20 or state['names'] != JOINTS or state['units'] != ['rad']*6
            or state['representation'] != 'measured_joint_position'):
        raise ValueError('Live policy requires canonical measured joint radians at 20Hz')
    if action['representation'] == 'absolute_joint_position_target':
        if action['names'] != JOINTS or action['units'] != ['rad']*6:
            raise ValueError('Invalid joint action contract')
        return 6
    if (action['representation'] != 'absolute_tcp_pose_target'
            or action['names'] != ['tcp_x','tcp_y','tcp_z','tcp_rx','tcp_ry','tcp_rz','gripper']
            or action['units'] != ['m']*3+['rad']*4 or action.get('frame') != 'robot_base'
            or action.get('rotation') != 'rotvec' or action.get('tcp') != 'fixed_expert_reference'):
        raise ValueError('Invalid TCP action contract')
    model = URDFKinematics(URDF)
    for key in ('body_tcp','hf_to_tcp'):
        value = np.asarray(action.get(key), float)
        if value.shape != (4,4) or not np.allclose(value, getattr(model,key), atol=1e-9, rtol=0):
            raise ValueError('TCP transform mismatch: '+key)
    return 7


def check_joint_command(command, measured, model, max_arm_step=.25):
    q, state = np.asarray(command, float), np.asarray(measured, float)
    if q.shape != (6,) or state.shape != (6,) or not np.isfinite(np.r_[q,state]).all():
        raise ValueError('Expected finite six-joint command and measured state')
    if np.any(q < model.limits[:,0]-1e-7) or np.any(q > model.limits[:,1]+1e-7):
        raise ValueError('Command violates joint limits; no clipping')
    if np.max(abs(q[:5]-state[:5])) > max_arm_step:
        raise ValueError('Command joint jump exceeds configured per-step bound')
    return q


def serve(socket, evidence):
    from multiprocessing.connection import Listener
    from lerobot.model.kinematics import RobotKinematics
    from .bridge_protocol import AUTHKEY
    root = Path(evidence); path = Path(socket)
    if path.exists(): raise FileExistsError(path)
    cfg = json.loads((root/'experiment.json').read_text())['action_space']
    if cfg['kind'] != 'tcp_absolute': raise ValueError('Expected TCP evidence')
    protocol = load_frozen_protocol(root/'paired_protocol.json', cfg['protocol_sha256'])
    if digest(URDF) != cfg['urdf_sha256'] or protocol['urdf_sha256'] != cfg['urdf_sha256']:
        raise ValueError('Qualified URDF mismatch')
    settings = policy_adapter_settings(protocol)
    hf = RobotKinematics(str(URDF), target_frame_name='gripper_frame_link', joint_names=ARM_JOINTS)
    hf.solver.mask_dof('gripper'); hf.solver.enable_joint_limits(True)
    adapter = PolicyTCPAdapter(URDFKinematics(URDF), hf, **settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Listener(str(path), family='AF_UNIX', authkey=AUTHKEY) as listener:
            path.chmod(0o600); print('IK_READY', flush=True)
            with listener.accept() as connection:
                while True:
                    try: message = connection.recv()
                    except EOFError: break
                    cmd = message['command']
                    if cmd == 'close': connection.send({'closed':True}); break
                    if cmd == 'info':
                        connection.send(dict(protocol_sha256=cfg['protocol_sha256'], urdf_sha256=cfg['urdf_sha256'], settings=settings)); continue
                    if cmd != 'solve': connection.send({'error':'Unknown command'}); continue
                    try:
                        result = adapter.solve(message['tcp_action'], message['measured_qpos'])
                        reply = asdict(result); reply['qpos'] = result.qpos.tolist()
                        connection.send(dict(accepted=True, **reply))
                    except Exception as exc:
                        connection.send(dict(accepted=False, failure=getattr(exc,'diagnostic',{'reason':str(exc)})))
    finally: path.unlink(missing_ok=True)


class LiveCommandGate:
    def __init__(self, base, args, model_info, root):
        self.base, self.args, self.root = base, args, Path(root)
        self.model = URDFKinematics(URDF); self.ik = None; self.checker = None
        self.max_arm_step = .25; self.resets = 0
        try:
            if model_info['action_dim'] == 7:
                if not getattr(args,'tcp_ik_socket',None) or not getattr(args,'validate_policy_path',False):
                    raise ValueError('TCP viewer requires --tcp_ik_socket and --validate_policy_path')
                self.ik = IKClient(args.tcp_ik_socket)
                info = self.ik.request('info'); cfg = model_info['action_space_config']
                if info['protocol_sha256'] != cfg['protocol_sha256'] or info['urdf_sha256'] != digest(URDF):
                    raise ValueError('IK and checkpoint protocol mismatch')
                self.max_arm_step = info['settings']['max_joint_step_rad']
        except BaseException:
            self.close(); raise

    def reset(self):
        if self.checker is not None: self.checker.close()
        from openreal2sim.simulation.maniskill.so101_pickplace.bounded.adapter import make_spec
        from openreal2sim.simulation.maniskill.so101_pickplace.bounded.client import PlanningClient
        self.checker = PlanningClient(make_spec(self.base, URDF.resolve()),
            self.root/f'path_check_{self.resets:03d}', timeout=10., diagnostic=True)
        self.resets += 1

    def convert_and_check(self, action, measured, step):
        diagnostics = {}
        if self.ik is not None:
            diagnostics['ik'] = self.ik.request('solve', tcp_action=np.asarray(action).tolist(), measured_qpos=measured.tolist())
            if not diagnostics['ik']['accepted']:
                return None, diagnostics
            action = diagnostics['ik']['qpos']
        try:
            q = check_joint_command(action, measured, self.model, self.max_arm_step).astype(np.float32)
            pose = self.base.agent.finger1_link.pose[0].sp
            relative = pose.inv()*self.base.cube.pose[0].sp
            payload = dict(op='validate',slot=0,qpos=measured.tolist(),
                object_relative=np.r_[relative.p,relative.q].tolist(),attached=False,
                positions=[measured.tolist(),q.tolist()])
            diagnostics['path'] = []
            for opening in sorted(set([float(measured[5]),float(q[5])])):
                row = self.checker.request(dict(payload,validation_gripper=opening),
                    dict(stage='POLICY',step=step))['diagnostic']
                diagnostics['path'].append(row)
                if not row['accepted']: return None, diagnostics
            return q, diagnostics
        except Exception as exc:
            diagnostics['failure'] = str(exc); return None, diagnostics

    def close(self):
        try:
            if self.checker is not None: self.checker.close(); self.checker=None
        finally:
            if self.ik is not None: self.ik.close(); self.ik=None


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--socket',required=True); p.add_argument('--evidence',required=True)
    a=p.parse_args(); serve(a.socket,a.evidence)
