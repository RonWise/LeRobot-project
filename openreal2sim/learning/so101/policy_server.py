"""Local SmolVLA inference service for the existing ManiSkill interactive viewer.

Run in the pinned learning container. The Python 3.9 viewer sends only native
RGB, measured joint radians and task text; no simulator state reaches the model.
"""
import argparse
import hashlib
import json
from multiprocessing.connection import Listener
from pathlib import Path
import random
import time

import numpy as np
import torch

from .bridge_protocol import unpack_observation
from .contract import JOINTS
from .live_tcp import validate_live_contract
from .policy_io import load_policy, tensor_observation
from .rtc_execution import RTCChunkExecutor, RTCSettings
from .live_policy import POLICY_AUTHKEY, WIRE_VERSION


def write_trace_chunk(root, episode, step, prediction):
    root = Path(root) if episode == 1 else Path(root)/f'episode_{episode:03d}'
    root.mkdir(parents=True, exist_ok=True)
    with (root/f'chunk_{step:06d}.npz').open('xb') as f:
        np.savez_compressed(f, prediction=prediction, step=step, episode=episode)


class PolicySession:
    def __init__(self, policy, pre, post, contract):
        self.action_dim = validate_live_contract(contract)
        self.action_representation = contract["action"]["representation"]
        if policy.name != 'smolvla' or policy.config.n_obs_steps != 1:
            raise ValueError('Viewer supports SmolVLA with one observed timestep')
        self.policy, self.pre, self.post = policy, pre, post
        self.default_k = policy.config.n_action_steps
        self.device = next(policy.parameters()).device
        self.rtc = None
        self.ready = False
        self.step = 0
        self.episode = 0
        self.fixed_batch = None

    def reset(self, *, mode='fixed', action_steps=None, seed=0, delay_steps=0,
              prefix_steps=None, guidance_weight=10., prefix_schedule='exp', num_envs=1):
        k = self.default_k if action_steps is None else action_steps
        h = self.policy.config.chunk_size
        if mode not in ('fixed', 'rtc'):
            raise ValueError('Unknown action chunk mode')
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError('Expected a positive number of environments')
        if num_envs > 1 and (mode != 'fixed' or self.action_dim != 6):
            raise ValueError('Batched inference requires fixed joint actions')
        if self.action_dim == 7 and mode != 'fixed':
            raise ValueError('TCP viewer currently qualifies fixed chunk execution only')
        if type(k) is not int or not 1 <= k <= h:
            raise ValueError('action_steps must be an integer in [1, chunk_size]')
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        settings = RTCSettings(k, delay_steps, prefix_steps, guidance_weight, prefix_schedule)
        if mode == 'rtc':
            settings = settings.resolve(self.policy)
        elif delay_steps != 0 or prefix_steps is not None or guidance_weight != 10. or prefix_schedule != 'exp':
            raise ValueError('RTC options require mode=rtc')
        # Validate all options before clearing a running episode.
        self.ready = False
        self.policy.config.n_action_steps = k
        self.policy.config.rtc_config = None
        self.policy.rtc_processor = None
        if hasattr(self.policy, 'model'):
            self.policy.model.rtc_processor = None
        self.policy.reset()
        self.fixed_batch = None
        for processor in (self.pre, self.post):
            if hasattr(processor, 'reset'):
                processor.reset()
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        self.rtc = RTCChunkExecutor(self.policy, self.post, settings) if mode == 'rtc' else None
        self.step = 0
        self.episode += 1
        self.mode, self.k = mode, k
        self.num_envs = num_envs
        self.active = [True] * num_envs
        self.ready = True
        self.trace = []
        return dict(mode=mode, action_steps=k, chunk_size=h, seed=seed, num_envs=num_envs,
                    rtc=None if self.rtc is None else vars(settings),
                    units='absolute_urdf_radians' if self.action_dim == 6 else 'base_xyz_m_rotvec_rad_gripper_rad',
                    action_representation=self.action_representation, joint_names=JOINTS, control_hz=20,
                    simulated_time='client integrates physics according to the rollout response settings')

    def act(self, step, observation):
        if not self.ready:
            raise RuntimeError('Policy session requires reset before the next action')
        n = self.num_envs
        active = observation.get('active', [True]*n)
        elapsed = observation.get('elapsed_steps')
        if (not isinstance(active, list) or len(active) != n or not any(active)
                or any(type(a) is not bool or (a and not old) for a, old in zip(active, self.active))
                or (step == 0 and not all(active))):
            raise ValueError('Invalid or reactivated batch slot')
        if (type(step) is not int or step != self.step or not isinstance(elapsed, list)
                or len(elapsed) != n or any(a and t != step for a, t in zip(active, elapsed))):
            raise ValueError('Expected consecutive, matching simulation and policy timesteps')
        if (observation.get('num_envs') != n or observation.get('control_hz') != 20 or
                observation.get('state_units') != 'absolute_urdf_radians' or
                observation.get('coordinate_profile_id') is not None):
            raise ValueError('Expected matching SO101 batch, absolute URDF radians, 20 Hz; no hardware conversion')
        # Small feedback remains mandatory on EVERY step, including queued actions.
        try:
            state = np.frombuffer(observation.get('state', b''), dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError('Expected six finite observed joints') from error
        if state.shape != (n*6,) or not np.isfinite(state).all():
            raise ValueError('Expected six finite observed joints per slot')
        task = observation.get('task')
        if not isinstance(task, list) or len(task) != n or any(not isinstance(t, str) or not t.strip() for t in task):
            raise ValueError('One nonempty task instruction per slot required')
        queried = (step % self.k == 0)
        obs = None
        if queried:
            if 'front' not in observation or 'wrist' not in observation:
                raise ValueError('Fresh front and wrist RGB required at every chunk query')
            obs = unpack_observation(observation)
        started = time.perf_counter()
        try:
            # Keep official pre/post processors and select_action in fixed mode.
            if self.rtc is None:
                with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16,
                                                           enabled=self.device.type == 'cuda'):
                    if queried:
                        self.fixed_batch = self.pre(tensor_observation(obs))
                    # n_obs_steps=1 is enforced above. Stock select_action uses
                    # its native action queue until the next chunk boundary;
                    # no new model forward or observation preprocessing occurs.
                    if self.fixed_batch is None:
                        raise RuntimeError('Missing fixed chunk input; reset the policy session')
                    # Every episode used the same policy seed in serial inference.
                    # Draw one original [1,H,D] noise tensor per query and repeat
                    # it across slots. Neither slot order nor parking changes RNG.
                    kwargs = {}
                    if queried and n > 1:
                        cfg = self.policy.config
                        noise = self.policy.model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), self.device)
                        kwargs['noise'] = noise.repeat(n, 1, 1)
                    action = self.post(self.policy.select_action(self.fixed_batch, **kwargs))
                    if (step + 1) % self.k == 0:
                        self.fixed_batch = None  # Release cached RGB tensors after the last command.
                query_step = step - step % self.k
                chunk_index = step % self.k
            else:
                batch = self.pre(tensor_observation(obs)) if queried else None
                action = self.rtc.select_action(batch, step)
                query_step = self.rtc.action_trace[-1]['query_step']
                chunk_index = self.rtc.action_trace[-1]['chunk_index']
            if action.shape != (n, self.action_dim) or not torch.isfinite(action).all():
                raise ValueError(f'Expected finite postprocessed commands [{n},{self.action_dim}]')
            command = action.detach().float().cpu().numpy()
        except BaseException:
            # A failed model/postprocessor may already have consumed queue state.
            self.ready = False
            self.fixed_batch = None
            raise
        reply = dict(action=command.tolist(), step=step, query_step=query_step,
                     chunk_index=chunk_index, queried=queried,
                     inference_wall_s=time.perf_counter()-started)
        self.trace.append(reply)
        self.active = active
        self.step += 1
        return reply


def serve(socket_path, checkpoint, contract_path, *, once=False, trace_dir=None):
    path = Path(socket_path).resolve()
    if len(str(path).encode()) >= 104:
        raise ValueError('Unix socket path is too long; use /app/outputs/smolvla.sock')
    if path.exists():
        raise FileExistsError(f'Socket already exists (do not overwrite another server): {path}')
    contract = json.loads(Path(contract_path).read_text())
    action_dim = validate_live_contract(contract)
    checkpoint = Path(checkpoint).resolve()
    model_hash = hashlib.sha256((checkpoint/'model.safetensors').read_bytes()).hexdigest()
    print(f'[Policy] Loading {checkpoint}', flush=True)
    policy, pre, post = load_policy(str(checkpoint))
    session = PolicySession(policy, pre, post, contract)
    if trace_dir:
        trace = Path(trace_dir); trace.mkdir(parents=True, exist_ok=False)
        original_chunk = policy._get_action_chunk
        def capture_chunk(*args, **kwargs):
            chunk = original_chunk(*args, **kwargs)
            physical = post(chunk.clone()).detach().float().cpu().numpy()
            write_trace_chunk(trace, session.episode, session.step, physical)
            return chunk
        policy._get_action_chunk = capture_chunk
    metadata = dict(wire_version=WIRE_VERSION, checkpoint=str(checkpoint), model_sha256=model_hash,
                    policy='smolvla', chunk_size=policy.config.chunk_size,
                    default_action_steps=policy.config.n_action_steps, modes=['fixed','rtc'],
                    contract=contract, runtime='LeRobot 0.4.4', action_dim=action_dim)
    if action_dim == 7:
        metadata['modes'] = ['fixed']
        metadata['action_space_config'] = json.loads((checkpoint/'so101_action_space.json').read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    listener = Listener(str(path), family='AF_UNIX', authkey=POLICY_AUTHKEY)
    path.chmod(0o600)
    print(f'[Policy] READY socket={path}; H={metadata["chunk_size"]}; K={metadata["default_action_steps"]}', flush=True)
    try:
        while True:
            connection = listener.accept()
            session.ready = False
            try:
                while True:
                    request = connection.recv()
                    try:
                        if request.get('wire_version') != WIRE_VERSION:
                            raise ValueError('Policy protocol version mismatch')
                        cmd = request['command']
                        if cmd == 'info':
                            reply = metadata
                        elif cmd == 'reset':
                            reply = session.reset(**request['settings'])
                            print(f'[Policy] RESET {reply}', flush=True)
                        elif cmd == 'act':
                            reply = session.act(request['step'], request['observation'])
                            if reply['queried']:
                                print(f'[Policy] step={reply["step"]} mode={session.mode} B={session.num_envs} K={session.k} inference={reply["inference_wall_s"]:.3f}s', flush=True)
                        elif cmd == 'close':
                            connection.send(dict(ok=True, value={'closed': True}))
                            break
                        else:
                            raise ValueError('Unknown policy command')
                        connection.send(dict(ok=True, value=reply))
                    except Exception as error:
                        connection.send(dict(ok=False, error=f'{type(error).__name__}: {error}'))
            except (EOFError, ConnectionError):
                print('[Policy] Viewer disconnected', flush=True)
            finally:
                connection.close()
                session.ready = False
                policy.reset()
                session.rtc = None
                session.fixed_batch = None
            if once:
                break
    finally:
        listener.close()
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--policy-contract', required=True)
    parser.add_argument('--once', action='store_true', help='Exit after one viewer disconnects (default: accept reconnects).')
    parser.add_argument('--trace-dir', help='Opt-in directory for full physical action chunks; must be new.')
    args = parser.parse_args()
    serve(args.socket, args.checkpoint, args.policy_contract, once=args.once, trace_dir=args.trace_dir)


if __name__ == '__main__':
    main()
