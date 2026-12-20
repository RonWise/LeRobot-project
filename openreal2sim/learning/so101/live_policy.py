"""Python 3.9 compatible support for live inference in the existing RC5 viewer.

No LeRobot/transformers import here: the pinned learning container owns weights.
"""
import json
import hashlib
import math
from multiprocessing.connection import Client
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from openreal2sim.simulation.so101_response import PolicyResponse, add_response_arguments
from openreal2sim.simulation.so101_wrist import PROFILES

POLICY_AUTHKEY = b'so101-local-policy-viewer-only'
WIRE_VERSION = 2  # RGB is required only on chunk-query steps; restart both processes.


def inference_max_steps():
    """Default for direct CLI calls. Make passes the value from the selected SETTINGS."""
    import yaml
    settings = Path(__file__).resolve().parents[3] / "configs/inference.yaml"
    return int(yaml.safe_load(settings.read_text())["max_steps"])


def add_live_arguments(parser):
    add_response_arguments(parser)
    parser.add_argument('--relaxed', action='store_true',
                        help='SIM plate placement: require a settled released cube, skip retreat, empty close and HOME.')
    parser.add_argument('--wrist-pose', '--wrist_pose', choices=PROFILES, help='Override the SO-101 wrist profile')
    parser.add_argument('--dagger_protocol', help='Frozen TRAIN-only one-takeover DAgger protocol.')
    parser.add_argument('--dagger_case', type=int, help='Attempt ID from --dagger_protocol.')
    parser.add_argument('--policy_socket', help='Live SmolVLA server Unix socket; alternative to NPZ/LeRobot replay.')
    parser.add_argument('--action_chunk_mode', choices=['fixed','rtc'], default='fixed',
                        help='fixed: official select_action, first K commands; rtc: stock guided overlapping chunks.')
    parser.add_argument('--action_steps', type=int, help='K executed actions per query (default: checkpoint). Fixed K=1 replans every step; K=H executes the full chunk.')
    parser.add_argument('--rtc_delay_steps', type=int, default=0, help='RTC overlap in steps. Disables synchronous chunk waits.')
    parser.add_argument('--rtc_prefix_steps', type=int)
    parser.add_argument('--rtc_guidance_weight', type=float, default=10.)
    parser.add_argument('--rtc_prefix_schedule', choices=['exp','linear','ones','zeros'], default='exp')
    parser.add_argument('--max_steps', type=int, help='Live episode horizon at 20 Hz (default from configs/inference.yaml).')
    parser.add_argument('--seed', type=int, default=42, help='Scene seed, reused on reset; also policy seed unless overridden.')
    parser.add_argument('--policy_seed', type=int, help='Separate policy RNG seed (default: --seed).')
    parser.add_argument('--policy_timeout', type=float, default=120.)
    parser.add_argument('--tcp_ik_socket', help='Qualified isolated IK service for TCP Absolute policies.')
    parser.add_argument('--validate_policy_path', action='store_true', help='Check bounds, arm jumps and table/plate/self collision path; mandatory for TCP.')
    parser.add_argument('--headless', action='store_true', help='Live-mode automatic rollout without opening a window.')
    parser.add_argument('--batch-slot', nargs=2, action='append', default=[], metavar=('KEY', 'OUTPUT'),
                        help='Additional compatible headless fixed-action episode in this GPU batch.')


def validate_live_arguments(args):
    if getattr(args, 'relaxed', False) and (not args.policy_socket or args.dagger_protocol):
        raise ValueError('--relaxed is only for live policy evaluation in SIM')
    if getattr(args, 'batch_slot', None) and (
            not args.policy_socket or not args.headless or not args.output_dir or args.action_chunk_mode != 'fixed'
            or args.lerobot_output or args.dagger_protocol or args.validate_policy_path or args.scene
            or args.object_placements_json_path or args.instruction or args.lerobot_task):
        raise ValueError('Batch slots require headless fixed simulation with a common scene and no overrides')
    if getattr(args,'dagger_protocol',None):
        if not args.policy_socket or not args.headless or args.action_chunk_mode!='fixed' or args.action_steps!=20 or args.dagger_case is None:
            raise ValueError('DAgger requires headless live fixed K20 and a frozen attempt ID')
    elif getattr(args,'dagger_case',None) is not None:raise ValueError('dagger_case requires dagger_protocol')
    if not args.policy_socket:
        if (args.action_chunk_mode != 'fixed' or args.action_steps is not None or args.rtc_delay_steps != 0 or
                args.rtc_prefix_steps is not None or args.rtc_guidance_weight != 10. or args.rtc_prefix_schedule != 'exp'):
            raise ValueError('Chunk settings require --policy_socket; recorded replay already contains executed commands')
        return
    if not args.config_path or not args.key:
        raise ValueError('Live inference requires --config_path and --key')
    if args.replay_mode != 'action' or args.control_mode not in (None, 'pd_joint_pos'):
        raise ValueError('SmolVLA uses physics and pd_joint_pos; state/kinematic/EE replay is incompatible')
    if args.max_steps is None:
        args.max_steps = inference_max_steps()
    if args.max_steps <= 0 or args.action_steps is not None and args.action_steps <= 0:
        raise ValueError('max_steps and action_steps must be positive')
    if not 0 <= args.seed < 2**32:
        raise ValueError('seed must be in [0,2**32)')
    if args.policy_seed is not None and not 0 <= args.policy_seed < 2**32:
        raise ValueError('policy_seed must be in [0,2**32)')
    if not math.isfinite(args.policy_timeout) or args.policy_timeout <= 0:
        raise ValueError('policy_timeout must be finite and positive')
    if not math.isfinite(args.playback_fps) or args.playback_fps <= 0:
        raise ValueError('playback_fps must be finite and positive')
    if args.action_chunk_mode == 'fixed' and (args.rtc_delay_steps != 0 or args.rtc_prefix_steps is not None or
                                             args.rtc_guidance_weight != 10. or args.rtc_prefix_schedule != 'exp'):
        raise ValueError('RTC options require --action_chunk_mode rtc')
    if args.lerobot_task and args.instruction and args.lerobot_task != args.instruction:
        raise ValueError('Recording task and model instruction must agree')
    if args.extract_embedded_bundle:
        raise ValueError('Live inference has no input NPZ bundle to extract')


def batch_cases(config, keys, seed, *, env_kwargs=None):
    """Route cube poses to reset and plate poses to the native per-env scene loader."""
    from .scene_guard import section_signature
    sections = [config['local'][key] for key in keys]
    if len(set(keys)) != len(keys) or len({section_signature(s, per_env_plate=True) for s in sections}) != 1:
        raise ValueError('Batch slots require distinct keys with matching assets, dimensions and settings')
    cases = []
    for section in sections:
        sim = section['simulation']
        if sim['manip_object_id'] != 'blue_cube' or sim['target_object_id'] != 'red_plate':
            raise ValueError('Batched inference expects the blue cube and red plate')
        cube = sim['object_placements']['blue_cube']
        x, y = cube['position'][:2]
        w, _, _, z = cube['orientation']
        plate = sim['object_placements']['red_plate']
        cases.append(dict(id=0, seed=seed, x=x, y=y, yaw=2*math.atan2(z, w),
                          plate_position=plate['position'], plate_orientation=plate['orientation']))
    if env_kwargs is not None:
        target = env_kwargs['object_placements']['red_plate']
        for field in ('position', 'orientation'):
            target[field+'_per_env'] = [case['plate_'+field] for case in cases]
    return cases


def verify_batch_plates(cases, poses):
    """Check PhysX readback in local scene coordinates before issuing any action."""
    expected_xy = np.asarray([c['plate_position'][:2] for c in cases])
    expected_q = np.asarray([c['plate_orientation'] for c in cases])
    if poses.shape != (len(cases), 7) or not np.isfinite(poses).all():
        raise ValueError('Invalid plate pose readback')
    # q and -q represent the same orientation. The loader derives Z from the mesh.
    error = np.minimum(np.linalg.norm(poses[:,3:] - expected_q, axis=1),
                       np.linalg.norm(poses[:,3:] + expected_q, axis=1))
    if not np.allclose(poses[:,:2], expected_xy, rtol=0, atol=1e-5) or (error > 1e-5).any():
        raise ValueError('Simulated plate pose does not match the requested batch slot')


def live_scene_task(key, config_path):
    """Explicit legacy tray support; plate geometry keeps its existing loader."""
    import copy
    from dataclasses import replace
    import yaml
    from openreal2sim.simulation.maniskill.so101_pickplace.config import ROOT, GEOMETRY, scene_task
    section = yaml.safe_load(Path(config_path).read_text())['local'][key]
    options = section.get('inference', {})
    kind = options.get('task_geometry', 'plate')
    if kind == 'plate':
        return scene_task(key, config=str(config_path))
    if kind != 'legacy_tray':
        raise ValueError('Unknown inference.task_geometry: '+str(kind))
    cfg = copy.deepcopy(section['simulation'])
    cfg['scene_json_path'] = str(ROOT/cfg['scene_json_path'])
    xy = tuple(options.get('spawn_xy', GEOMETRY.spawn_xy))
    yaw = float(options.get('spawn_yaw', 0.))
    if len(xy) != 2 or not all(math.isfinite(v) for v in (*xy, yaw)):
        raise ValueError('Legacy tray spawn must be finite XY/yaw')
    if cfg.get('manip_object_id') != '1':
        raise ValueError('Legacy tray requires original cube object 1')
    return cfg, replace(GEOMETRY, spawn_xy=xy, spawn_yaw=yaw)


class FrameSpool:
    """Lossless, bounded-memory manual video/GIF buffer on disk, cleared on reset."""
    def __init__(self, root):
        Path(root).mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix='.viewer_frames_', dir=root))
        self.count = 0
        self.shape = None
    def append(self, frame):
        from PIL import Image
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError('Viewer video requires uint8 RGB')
        if self.shape is not None and self.shape != frame.shape:
            raise ValueError('Live camera resolution changed during recording')
        self.shape = frame.shape
        Image.fromarray(frame).save(self.directory/f'{self.count:06d}.png', compress_level=1)
        self.count += 1
    def __len__(self):
        return self.count
    def __getitem__(self, index):
        from PIL import Image
        if not 0 <= index < self.count:
            raise IndexError(index)
        with Image.open(self.directory/f'{index:06d}.png') as image:
            return np.array(image)
    def clear(self):
        for path in self.directory.iterdir():
            path.unlink()
        self.count = 0
        self.shape = None
    def close(self):
        shutil.rmtree(self.directory, ignore_errors=True)


class PolicyClient:
    def __init__(self, path, *, timeout=120.):
        self.timeout = timeout
        self.connection = Client(str(path), family='AF_UNIX', authkey=POLICY_AUTHKEY)
        self.closed = False
    def request(self, command, *, pump=None, **kwargs):
        self.connection.send(dict(wire_version=WIRE_VERSION, command=command, **kwargs))
        deadline = time.monotonic()+self.timeout
        while not self.connection.poll(.01):
            if time.monotonic() > deadline:
                self.connection.close();self.closed=True
                raise TimeoutError('Policy server timed out; no simulation step was executed')
            if pump is not None:
                pump()
        result = self.connection.recv()
        if not result.get('ok'):
            raise RuntimeError(result.get('error', 'Policy server error'))
        return result['value']
    def close(self):
        if self.closed:
            return
        try:
            self.request('close')
        finally:
            self.connection.close();self.closed=True


def snapshot_policy_observation(env, obs):
    """Own the observation returned by reset/step before any spectator rendering."""
    from .dataset_io.recording import cpu
    frames = {name: {'rgb': cpu(obs['sensor_data'][name]['rgb'])}
              for name in ('base_camera', 'wrist_camera')}
    for value in frames.values():
        if value['rgb'].dtype != np.uint8 or value['rgb'].ndim != 4:
            raise ValueError('Expected native batched uint8 RGB')
    return {'sensor_data': frames}, cpu(env.unwrapped.agent.robot.get_qpos()).astype(np.float32)


class LiveRollout:
    """Remote actions plus existing streaming recorder; one GUI owns simulation time."""
    def __init__(self, env, args, context):
        from .dataset_io.client import DatasetSession, client_from_args
        from .dataset_io.jobs import atomic_json
        from openreal2sim.simulation.maniskill.so101_pickplace.recorder import RawBatchRecorder
        self.env, self.args, self.context = env, args, context
        self.root = Path(args.output_dir).resolve()
        slots = [(context.key, args.output_dir), *getattr(args, 'batch_slot', [])]
        self.keys = [key for key, _ in slots]
        self.roots = [Path(path).resolve() for _, path in slots]
        self.n = len(slots)
        if self.n != env.unwrapped.num_envs or len(set(self.roots)) != self.n:
            raise ValueError('Expected one distinct output per GPU environment')
        self.cases = context.payload['batch_cases'] if self.n > 1 else None
        self.client = PolicyClient(args.policy_socket, timeout=args.policy_timeout)
        self.dataset = None
        self.recorder = None
        self.command_gate = None
        try:
            self.model = self.client.request('info')
            if self.model['wire_version'] != WIRE_VERSION or self.model['action_dim'] not in (6,7):
                raise ValueError('Incompatible SmolVLA server protocol')
            if self.n > 1 and self.model['action_dim'] != 6:
                raise ValueError('Batch slots require joint actions')
            if self.model['action_dim'] == 7 or getattr(args,'validate_policy_path',False):
                from .live_tcp import LiveCommandGate
                self.command_gate = LiveCommandGate(env.unwrapped,args,self.model,self.root)
            if args.lerobot_output:
                self.dataset = DatasetSession(args.lerobot_output, client_from_args(args), args.lerobot_repo_id)
            self.recorder = RawBatchRecorder(self.root/'rollouts', self.n, raw=bool(self.dataset),
                instruction=context.instruction, slot_outputs=[root/'rollouts' for root in self.roots])
            self.configs = [context.runtime_config_path]
            for i, (key, output) in enumerate(slots):
                root = self.roots[i]
                if i:
                    root.mkdir(parents=True, exist_ok=False)
                    self.configs.append(root/'runtime_config.yaml')
                    shutil.copyfile(context.runtime_config_path, self.configs[i])
                with (root/'run_manifest.json').open('x') as stream:
                    json.dump(dict(model=self.model, config_path=str(self.configs[i]), key=key,
                                   instruction=context.instruction, arguments=dict(vars(args),key=key,output_dir=output),
                                   source='live_model', planner_calls=0), stream, indent=2)
                atomic_json(root/'status.json',dict(status='READY',steps=0))
        except BaseException:
            if self.recorder is not None:self.recorder.close()
            if self.command_gate is not None:self.command_gate.close()
            self.client.close()
            raise
        self.episode = 0
        self.active = False
        self.traces = [[] for _ in slots]
        self.last_reply = None
        self.last_query_wall_s = 0.
        self.last_info = {}
        self.protocol = None
        self.pump = None
        self.failure = None

    def reset(self, observation):
        from .dataset_io.jobs import atomic_json
        if self.cases is not None:
            poses = self.env.unwrapped.floor.pose.raw_pose.detach().cpu().numpy()
            verify_batch_plates(self.cases, poses)
            for case, pose in zip(self.cases, poses):
                case['plate_pose_readback'] = pose.tolist()
        self.observation, self.observed_state = snapshot_policy_observation(self.env, observation)
        if self.command_gate is not None:self.command_gate.reset()
        self.protocol = self.client.request('reset',settings=dict(mode=self.args.action_chunk_mode, num_envs=self.n,
            action_steps=self.args.action_steps, seed=self.args.seed if self.args.policy_seed is None else self.args.policy_seed, delay_steps=self.args.rtc_delay_steps,
            prefix_steps=self.args.rtc_prefix_steps, guidance_weight=self.args.rtc_guidance_weight,
            prefix_schedule=self.args.rtc_prefix_schedule),pump=self.pump)
        if getattr(self.args, 'relaxed', False):
            self.protocol['relaxed'] = True
        if self.protocol.get('num_envs', 1) != self.n:
            raise RuntimeError('Simulator and policy batch sizes differ')
        self.traces=[[] for _ in self.keys]
        self.running=[True]*self.n
        self.last_reply=None;self.last_query_wall_s=0.;self.last_info={}
        # RTC already models chunk overlap. Never add a second synchronous wait.
        timing = 'ideal' if self.protocol['mode'] == 'rtc' else self.args.policy_timing
        self.response = PolicyResponse(timing, self.args.gripper_response)
        for i, root in enumerate(self.roots):
            atomic_json(root/'execution_protocol.json',dict(self.protocol, response=self.response.settings(),
                        wrist_profile=self.env.unwrapped.so101_wrist_profile, slot=i, batch_keys=self.keys))
        print('[Inference] '+json.dumps(self.protocol),flush=True)

    def action(self, step):
        from .contract import JOINTS
        base=self.env.unwrapped
        if [j.name for j in base.agent.robot.active_joints] != JOINTS or base.control_freq != 20:
            raise ValueError('Simulation joint order/control frequency differs from model contract')
        obs=self.observation
        q=base.agent.robot.get_qpos().detach().cpu().numpy().astype(np.float32)
        if not np.array_equal(q, self.observed_state):
            raise RuntimeError('Robot state changed outside env.step; reset before requesting another policy action')
        # Use the server's accepted K (including checkpoint default / GUI reset),
        # not the optional CLI value. RTC queries follow the same K-step schedule;
        # delayed commitment of its chunk does not require another observation.
        queried = step % self.protocol['action_steps'] == 0
        payload=dict(num_envs=self.n,control_hz=20,state_units='absolute_urdf_radians',state=q.tobytes(),
            task=[self.context.instruction]*self.n,elapsed_steps=base.elapsed_steps.cpu().tolist())
        if self.n > 1:
            payload.update(active=self.running)
        if queried:
            payload.update(
                front=obs['sensor_data']['base_camera']['rgb'].tobytes(),
                wrist=obs['sensor_data']['wrist_camera']['rgb'].tobytes(),
                camera_shapes={name:list(obs['sensor_data'][camera]['rgb'].shape[1:]) for name,camera in
                               [('front','base_camera'),('wrist','wrist_camera')]})
        reply=self.client.request('act',step=step,observation=payload,pump=self.pump)
        action=np.asarray(reply['action'],np.float32)
        if (reply['step'] != step or reply['queried'] != queried or
                action.shape!=(self.n,self.model['action_dim']) or not np.isfinite(action).all()):
            raise ValueError('Invalid or stale policy action')
        if queried:
            self.hashes = [{name:hashlib.sha256(memoryview(payload[name])[i*width:(i+1)*width]).hexdigest()
                            for name in ('front','wrist','state') for width in [len(payload[name])//self.n]}
                           for i in range(self.n)]
            reply['observation_sha256'] = self.hashes[0]
        self.last_reply=reply
        if self.command_gate is not None:
            from .dataset_io.jobs import atomic_json
            applied, diagnostics = self.command_gate.convert_and_check(action[0], q[0], step)
            reply['command_gate'] = diagnostics
            if applied is None:
                atomic_json(self.root/'rejected_command.json',dict(step=step,reply=reply,measured_state=q.tolist()))
                raise RuntimeError('Policy command rejected; no physics step: '+json.dumps(diagnostics))
            reply['executed_joint_target'] = applied.tolist()
            action = applied[None]
        if reply['queried']:
            self.last_query_wall_s = reply['inference_wall_s']
            print(f'[Inference] step={step} mode={self.protocol["mode"]} K={self.protocol["action_steps"]} chunk={reply["query_step"]}:{reply["chunk_index"]} latency={reply["inference_wall_s"]:.3f}s',flush=True)
        if self.n == 1:
            return action[0]
        parked = np.logical_not(self.running)
        action[parked] = q[parked]
        return action

    def step(self, action):
        from .dataset_io.jobs import atomic_json
        from .dataset_io.recording import cpu
        base = self.env.unwrapped
        before = self.observed_state
        if not self.active:
            g = base.task_geometry
            cases = self.cases or [dict(id=self.episode, seed=self.args.seed,
                                        x=g.spawn_xy[0], y=g.spawn_xy[1], yaw=g.spawn_yaw)]
            for i, case in enumerate(cases):
                self.recorder.start(i, case, self.observation, before[i])
            self.active = True
        result = self.response.step(self.env, action, index=self.last_reply['step'],
                                    query=self.last_reply['queried'], wall_s=self.last_query_wall_s)
        self.last_reply.update(hold_ticks=self.response.last_hold, physics_ticks=self.response.ticks)
        obs, _, term, trunc, info = result
        self.observation, self.observed_state = snapshot_policy_observation(self.env, obs)
        metrics = {k:cpu(v) for k,v in info.items() if hasattr(v,'ndim') and v.ndim == 1}
        applied = cpu(base.agent.controller.applied_action)
        clipping = cpu(base.agent.controller.clipping_flag)
        cube = cpu(base.cube.pose.raw_pose)
        term, trunc = cpu(term), cpu(trunc)
        targets = np.asarray(action).reshape(self.n, 6)
        for i, root in enumerate(self.roots):
            if not self.running[i]:
                continue
            row = {k:v[i].item() for k,v in metrics.items()}
            if i == 0:
                self.last_info = row
            reply = dict(self.last_reply, action=[self.last_reply['action'][i]])
            if reply['queried']:
                reply['observation_sha256'] = self.hashes[i]
            self.recorder.append(i, self.observation, before[i], targets[i], applied[i], clipping[i],
                self.observed_state[i], 'SMOLVLA_'+self.protocol['mode'].upper(), row, term[i], trunc[i], cube[i])
            self.traces[i].append(reply)
            atomic_json(root/'status.json',dict(status='RUNNING',episode=self.episode,
                steps=reply['step']+1,mode=self.protocol['mode'],K=self.protocol['action_steps'],
                last_action=reply,metrics=row))
            if self.n > 1 and (term[i] or trunc[i]):
                self._finish_slot(i, 'success' if row['success'] else 'terminal_or_horizon', row, False)
        if self.n > 1:
            if not any(self.running):
                self.active = False
                self.episode += 1
            elif (term | trunc).any():
                self._park_terminal_slots(np.flatnonzero(term | trunc).tolist())
        return result

    def _park_terminal_slots(self, indices):
        """Reset only retired slots. Preserve active frames, physics and chunk positions."""
        import torch
        base = self.env.unwrapped
        keep = [i for i, active in enumerate(self.running) if active]
        def snapshot():
            return [t[keep].clone() for t in (base.agent.robot.get_qpos(), base.cube.pose.raw_pose, base.floor.pose.raw_pose,
                    base.agent.controller._target_qpos, base.history.stable, base.elapsed_steps)]
        before = snapshot()
        self.env.reset(seed=self.args.seed, options=dict(env_idx=torch.tensor(indices, device=base.device),
                       cases=[self.cases[i] for i in indices]))
        if any(not torch.equal(a,b) for a,b in zip(before, snapshot())):
            raise RuntimeError('Partial reset changed a running episode')
        q = base.agent.robot.get_qpos()
        self.observed_state[indices] = q[indices].detach().cpu().numpy()
        self.response.park(indices, q)

    def _finish_slot(self, i, reason, info, discard):
        from .dataset_io.jobs import atomic_json
        outcome=dict(success=bool(info.get('success',False)),reason=reason,
                     final_info=info,steps=len(self.recorder.records[i]),discarded=discard)
        path=Path(self.recorder.finish(i,outcome,dict(source='smolvla_inference',
            config_path=str(self.configs[i]),scene_key=self.keys[i],
            policy=self.model,execution=dict(self.protocol,slot=i,batch_keys=self.keys),planner_calls=0,
            response=self.response.settings(),wrist_profile=self.env.unwrapped.so101_wrist_profile),
            policy_trace=self.traces[i]))
        metadata=json.loads((path/'metadata.json').read_text())
        metadata.update(collection_kind='smolvla_inference',quality='INTERACTIVE_MODEL_ROLLOUT; not expert demonstrations')
        atomic_json(path/'metadata.json',metadata)
        atomic_json(path/'policy_trace.json',self.traces[i])
        if self.dataset is not None and not discard:
            self.dataset.add(path)
        self.running[i] = False
        self.traces[i] = []
        atomic_json(self.roots[i]/'status.json',dict(status='EPISODE_SAVED',artifact=str(path),outcome=outcome))
        metric = 'placement_success' if self.protocol.get('relaxed') else 'full_task_success'
        print(f'[Inference] {reason}; {metric}={outcome["success"]}; {path}',flush=True)

    def finish(self, reason='boundary', discard=False):
        if not self.active:
            return
        if self.n > 1:
            # Partial batches are never published as completed series entries.
            self.failure = self.failure or 'Interrupted batch: '+reason
            return
        self._finish_slot(0, reason, self.last_info, discard)
        self.active=False
        self.episode+=1

    def close(self):
        from .dataset_io.jobs import atomic_json
        try:
            # Release the model before draining local encoders/dataset exports.
            self.client.close()
            self.finish('error' if self.failure else 'viewer_closed')
            for root in self.roots:
                atomic_json(root/'status.json',dict(status='FINALIZING',episodes=self.episode))
            self.recorder.finalize_lerobot()
            if self.dataset is not None:self.dataset.close()
        except BaseException as error:
            self.failure = f'{type(error).__name__}: {error}'
            raise
        finally:
            try:
                if self.command_gate is not None:self.command_gate.close()
                self.recorder.close()
            finally:
                for root in self.roots:
                    atomic_json(root/'status.json',dict(status='FAILED' if self.failure else 'COMPLETE',
                        episodes=self.episode,error=self.failure))
