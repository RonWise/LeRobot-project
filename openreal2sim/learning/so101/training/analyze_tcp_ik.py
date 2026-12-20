"""Offline first-command IK audit of saved probes, never an environment rollout.

Use the isolated Placo qualification environment. Report controller rejection,
not a mathematical proof of unreachable pose. No object data enter the solver.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from ..tcp_contract import URDFKinematics, PolicyTCPAdapter, decode_tcp_action, pose_error, ARM_JOINTS, IKFailure
from .action_space import load_frozen_protocol
from .evidence import digest, save_json


def policy_adapter_settings(protocol):
    """Explicit conversion of the recorded controller schema; no runtime defaults."""
    try:
        q = protocol['controller']['qualification']
        p = protocol['controller']['policy_execution']
        values = {
            'position_tolerance_m': q['position_m'],
            'rotation_tolerance_rad': q['orientation_rad'],
            'policy_position_tolerance_m': p['position_tolerance_m'],
            'policy_rotation_tolerance_rad': np.deg2rad(p['rotation_tolerance_deg']),
            'max_iterations': p['max_iterations'], 'timeout_s': p['timeout_s'],
            'max_joint_step_rad': p['max_arm_step_rad'],
            'position_weight': p['position_weight'], 'orientation_weight': p['orientation_weight'],
        }
        if any(isinstance(v, bool) or not np.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError('settings must be positive finite scalars')
        if type(values['max_iterations']) is not int:
            raise ValueError('max_iterations must be an integer')
        if (values['position_tolerance_m'] > values['policy_position_tolerance_m']
                or values['rotation_tolerance_rad'] > values['policy_rotation_tolerance_rad']):
            raise ValueError('qualification tolerance exceeds policy tolerance')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Invalid or missing frozen controller settings: '+str(exc)) from exc
    return values


def analyze(evidence, step, split, out):
    from lerobot.model.kinematics import RobotKinematics
    evidence = Path(evidence); out = Path(out)
    if out.exists(): raise FileExistsError(out)
    spec = json.loads((evidence/'experiment.json').read_text()); cfg = spec['action_space']
    if cfg['kind'] != 'tcp_absolute': raise ValueError('TCP action-space evidence required')
    if not cfg.get('protocol_sha256'):
        raise ValueError('Missing frozen protocol hash; explicitly migrate a copy of legacy evidence before analysis')
    protocol = load_frozen_protocol(evidence/'paired_protocol.json', cfg['protocol_sha256'])
    settings = policy_adapter_settings(protocol)
    if protocol['urdf_sha256'] != cfg['urdf_sha256']: raise ValueError('Frozen protocol URDF mismatch')
    frozen_urdf = evidence/Path(cfg['urdf']).name
    if digest(frozen_urdf) != cfg['urdf_sha256']: raise ValueError('Frozen URDF hash mismatch')
    model = URDFKinematics(frozen_urdf)
    # Placo needs adjacent meshes, so verify and use original qualified asset tree.
    if digest(cfg['urdf']) != cfg['urdf_sha256']: raise ValueError('Runtime URDF hash mismatch')
    hf = RobotKinematics(cfg['urdf'], target_frame_name='gripper_frame_link', joint_names=ARM_JOINTS)
    hf.solver.mask_dof('gripper'); hf.solver.enable_joint_limits(True)
    adapter = PolicyTCPAdapter(model, hf, **settings)
    source = evidence/'predictions'/f'{split}_{step:06d}.npz'
    with np.load(source, allow_pickle=False) as data:
        z = dict(data)
    pred, target, valid = z['prediction'], z['target'], z['valid']
    if (pred.ndim != 3 or pred.shape != target.shape or pred.shape[-1] != 7
            or pred.shape[1] < 1 or valid.shape != pred.shape[:2] or valid.dtype != np.bool_):
        raise ValueError('Invalid prediction/target/mask shapes')
    state = z['observation_state']
    if state.ndim not in (2, 3) or state.shape[0] != len(pred) or state.shape[-1] != 6:
        raise ValueError('Invalid measured state shape')
    states = state.reshape(len(pred), -1, 6)[:, -1]
    for key in ('episode_index', 'frame_index', 'window_start_stage'):
        if z[key].shape != (len(pred),): raise ValueError('Invalid probe identity shape: '+key)
    rows = []
    for i, state in enumerate(states):
        if not valid[i, 0]: continue
        command, truth = pred[i, 0], target[i, 0]
        r = {'episode_index': int(z['episode_index'][i]), 'frame_index': int(z['frame_index'][i]),
             'stage': str(z['window_start_stage'][i]), 'input_valid': True, 'accepted': False}
        # Corrupt reference/observations are data errors, not policy rejections.
        try:
            expert, _ = decode_tcp_action(truth)
        except ValueError as exc:
            r.update(input_valid=False, failure={'reason': 'invalid_ground_truth', 'detail': str(exc)})
            rows.append(r); continue
        if not np.isfinite(state).all():
            r.update(input_valid=False, failure={'reason': 'invalid_measured_state'})
            rows.append(r); continue
        if not np.isfinite(command).all():
            r['failure'] = {'reason': 'nonfinite_prediction'}
            rows.append(r); continue
        try:
            desired, _ = decode_tcp_action(command)
            r.update(prediction_xyz_error_m=(desired[:3, 3]-expert[:3, 3]).tolist(),
                     prediction_orientation_error_rad=pose_error(desired, expert)[1])
            result = adapter.solve(command, state)
            r.update(accepted=True, ik=asdict(result)); r['ik']['qpos'] = result.qpos.tolist()
            executed = model.tcp(result.qpos)
            r['after_ik_xyz_error_m'] = (executed[:3, 3]-expert[:3, 3]).tolist()
            r['after_ik_orientation_error_rad'] = pose_error(executed, expert)[1]
        except (IKFailure, ValueError) as exc:
            r.update(accepted=False, failure=getattr(exc, 'diagnostic', {'reason': str(exc)}))
        rows.append(r)
    attempts = sum(r['input_valid'] for r in rows)
    accepted = sum(r['accepted'] for r in rows)
    save_json(out, {'scope': 'First predicted action at each teacher-forced probe only; NO PHYSICS',
        'source_sha256': digest(source), 'protocol_sha256': cfg['protocol_sha256'],
        'windows': len(rows), 'invalid_input_windows': len(rows)-attempts,
        'attempts': attempts, 'accepted': accepted, 'rejection_fraction': (attempts-accepted)/attempts if attempts else None,
        'rejection_interpretation': 'Numerical residual, nonfinite prediction, bounds, gripper, jump or timeout; not proof of mathematical unreachability. Invalid reference/state excluded from denominator.',
        'settings': {'position_tolerance_m': adapter.policy_position_tolerance_m,
            'rotation_tolerance_rad': adapter.policy_rotation_tolerance_rad, 'max_joint_step_rad': adapter.max_joint_step_rad,
            'max_iterations': adapter.max_iterations, 'timeout_s': adapter.timeout_s,
            'position_weight': adapter.position_weight, 'orientation_weight': adapter.orientation_weight,
            'qualification_position_tolerance_m': adapter.position_tolerance_m,
            'qualification_rotation_tolerance_rad': adapter.rotation_tolerance_rad}, 'rows': rows})
    return {'attempts': attempts, 'accepted': accepted, 'invalid_input_windows': len(rows)-attempts, 'report': str(out)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--evidence', required=True)
    p.add_argument('--step', type=int, required=True); p.add_argument('--split', choices=['train','validation'], default='validation')
    p.add_argument('--out', required=True); a = p.parse_args(); print(analyze(a.evidence, a.step, a.split, a.out))
