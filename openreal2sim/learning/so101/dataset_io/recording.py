"""SO101 interactive recording shared by the existing teleop and replay GUIs."""
import json
import yaml
from pathlib import Path
import time

import numpy as np

from .client import DatasetSession, client_from_args, atomic_json
from ..contract import JOINTS, CAMERAS, FPS


def cpu(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def capture(env):
    base = env.unwrapped
    base.scene.update_render()
    base.capture_sensor_data()
    frames = {}
    for name in CAMERAS.values():
        value = cpu(base.scene.sensors[name].get_obs(rgb=True, depth=False, position=False, segmentation=False)['rgb'])
        if value.ndim == 4:
            value = value[0]
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(f'{name} must supply native uint8 RGB')
        frames[name] = value
    return frames


def joint_targets(agent, ui_action):
    """Record actual IK output in EE mode, original joint commands in joint mode."""
    controller = agent.controller
    if hasattr(controller, 'commanded_action'):
        return cpu(controller.commanded_action).reshape(-1), cpu(controller.applied_action).reshape(-1)
    if not hasattr(controller, 'controllers'):
        raise ValueError('Controller does not expose SO101 joint targets')
    targets = np.full(6, np.nan, np.float32)
    for sub in controller.controllers.values():
        indices = cpu(sub.active_joint_indices).astype(int).reshape(-1)
        targets[indices] = cpu(sub._target_qpos).reshape(-1)
    if not np.isfinite(targets).all():
        raise ValueError('Incomplete SO101 IK/gripper joint targets')
    return targets, targets.copy()


class InteractiveRecorder:
    def __init__(self, env, args, *, kind, task, provenance):
        base = env.unwrapped
        if base.agent.uid != 'so101_openr2s' or base.num_envs != 1:
            raise ValueError('LeRobot GUI recording currently requires one SO101')
        if base.control_freq != FPS:
            raise ValueError('SO101 dataset contract requires actual 20 Hz control')
        if [j.name for j in base.agent.robot.active_joints] != JOINTS:
            raise ValueError('Joint order mismatch')
        self.env, self.kind = env, kind
        self.task = args.lerobot_task or task
        if not self.task or not self.task.strip():
            raise ValueError('Nonempty --lerobot_task is required')
        self.provenance = dict(provenance, control_mode=base.agent.control_mode,
                               fps=FPS, source=kind, geometry_status='PROVISIONAL')
        config = provenance.get('config_path')
        if config and Path(config).is_file():
            self.provenance['config_snapshot'] = Path(config).read_text()
        self.session = DatasetSession(args.lerobot_output, client_from_args(args), args.lerobot_repo_id)
        self.clear()
        print('[LeRobot] Recording both native cameras and six joint targets. F9=episode boundary, F10=discard current episode. Dataset finalized on exit.', flush=True)

    def clear(self):
        self.rows = []
        self.frames = {name: [] for name in CAMERAS.values()}
        self.start = None

    def before(self):
        state = cpu(self.env.unwrapped.agent.robot.get_qpos()).reshape(6)
        if not self.rows:
            self.start = time.monotonic()
            for name, value in capture(self.env).items():
                self.frames[name] = [value]
        else:
            if not np.allclose(state, self.rows[-1]['next_measured_state'], atol=1e-6, rtol=0):
                raise RuntimeError('Reset/state change without closing the LeRobot episode')
        return state

    def after(self, before, ui_action, *, terminated=False, truncated=False, kinematic_target=None):
        after = cpu(self.env.unwrapped.agent.robot.get_qpos()).reshape(6)
        if kinematic_target is None:
            command, applied = joint_targets(self.env.unwrapped.agent, ui_action)
        else:
            command = applied = np.asarray(kinematic_target, np.float32)
        row = dict(measured_state=before.astype(np.float32), commanded_action=command.astype(np.float32),
                   applied_action=applied.astype(np.float32), clipping_flag=command != applied,
                   next_measured_state=after.astype(np.float32), ui_action=np.asarray(ui_action, np.float32),
                   terminated=bool(terminated), truncated=bool(truncated), wall_s=time.monotonic()-self.start)
        for name, value in capture(self.env).items():
            self.frames[name].append(value)
        self.rows.append(row)

    def step(self, action):
        before = self.before()
        result = self.env.step(action)
        self.after(before, action, terminated=result[2], truncated=result[3])
        return result

    def finish(self, reason='boundary', discard=False):
        if discard or not self.rows:
            if discard:
                print(f'[LeRobot] Discarded current {len(self.rows)} steps.', flush=True)
            self.clear()
            return
        count = len(self.rows)
        target = self.session.staging / f'episode_{len(self.session.episodes):06d}'
        target.mkdir()
        keys = ['measured_state', 'commanded_action', 'applied_action', 'clipping_flag',
                'next_measured_state', 'ui_action', 'terminated', 'truncated']
        arrays = {key:np.stack([r[key] for r in self.rows]) for key in keys}
        arrays.update({name:np.stack(frames) for name, frames in self.frames.items()})
        arrays.update(timestamp_s=np.arange(count+1)/FPS,
                      wall_timestamp_s=np.r_[0.,[r['wall_s'] for r in self.rows]],
                      terminal_measured_state=arrays['next_measured_state'][-1])
        snapshot=self.provenance.get('config_snapshot')
        key=self.provenance.get('key')
        if snapshot and key:
            config=yaml.safe_load(snapshot)
            sim=config['local'][key]['simulation']
            sim['control_mode']='pd_joint_pos'
            sim['robot_init_qpos']=arrays['measured_state'][0].tolist()
            sim['robot_init_qpos_noise']=0.
            arrays['embedded_runtime_config_yaml']=yaml.safe_dump(config,sort_keys=False)
            arrays['embedded_runtime_request_json']=json.dumps(dict(
                key=key,task_object_id=sim.get('manip_object_id','blue_cube'),
                task_type='pick_and_place',dense_episode_instruction=self.task))
        np.savez_compressed(target/'trajectory.npz', **arrays)
        metadata = dict(collection_kind=self.kind, task_instruction=self.task,
                        outcome=dict(success=None, reason=reason),
                        quality='UNQUALIFIED_INTERACTIVE; no independent task success assertion',
                        camera_shapes={name:list(frames[0].shape) for name,frames in self.frames.items()},
                        provenance=self.provenance, units='absolute radians; RGB uint8',
                        action_count=count, frame_count=count+1, terminal_has_action=False)
        atomic_json(target/'metadata.json', metadata)
        self.session.add(target)
        print(f'[LeRobot] Buffered episode {len(self.session.episodes)-1}: {count} actions, terminal sidecar. {target}', flush=True)
        self.clear()

    def close(self):
        self.finish('exit')
        return self.session.close()
