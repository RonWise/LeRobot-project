"""Synchronous RTC execution using LeRobot's processor and ActionQueue.

Simulation time is explicit: an optional fixed delay is emulated by executing
old commands before committing the new chunk. Wall-clock inference time never
silently advances the simulator or skips actions. This is not a hardware driver.
"""
from dataclasses import dataclass
import math
import time

import torch
from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig


@dataclass(frozen=True)
class RTCSettings:
    action_steps: int | None = None
    delay_steps: int = 0
    prefix_steps: int | None = None
    guidance_weight: float = 10.0
    prefix_schedule: str = 'exp'

    def resolve(self, policy):
        horizon = policy.config.chunk_size
        k = policy.config.n_action_steps if self.action_steps is None else self.action_steps
        if type(k) is not int or not 1 <= k < horizon:
            raise ValueError('RTC requires integer 1 <= action_steps < chunk_size (an overlapping tail)')
        prefix = min(k, horizon-k) if self.prefix_steps is None else self.prefix_steps
        if type(prefix) is not int or not 1 <= prefix <= horizon-k:
            raise ValueError('prefix_steps must be in [1, chunk_size - action_steps]')
        d = self.delay_steps
        if type(d) is not int or not 0 <= d < k or d > prefix:
            raise ValueError('delay_steps must satisfy 0 <= delay < action_steps and delay <= prefix_steps')
        if not math.isfinite(self.guidance_weight) or self.guidance_weight <= 0:
            raise ValueError('guidance_weight must be finite and positive')
        if self.prefix_schedule not in ('exp', 'linear', 'ones', 'zeros'):
            raise ValueError('Unknown RTC prefix schedule')
        return RTCSettings(k, d, prefix, self.guidance_weight, self.prefix_schedule)


class RTCChunkExecutor:
    """N=1 SO101 executor; original normalized chunks are separate from commands.

    A query at t predicts indices t..t+H-1. With delay d, the old queue supplies
    steps t..t+d-1, then the new chunk is installed starting at index d. Queries
    remain K simulation ticks apart, including the d old-prefix ticks.
    """
    def __init__(self, policy, postprocessor, settings=RTCSettings()):
        self.settings = settings.resolve(policy)  # Validate before mutating config.
        if policy.name != 'smolvla':
            raise ValueError('This executor is qualified only for SmolVLA')
        self.policy = policy
        self.postprocessor = postprocessor
        self.horizon = policy.config.chunk_size
        self.device = next(policy.parameters()).device
        self.rtc_config = RTCConfig(
            enabled=True,
            execution_horizon=self.settings.prefix_steps,
            max_guidance_weight=self.settings.guidance_weight,
            prefix_attention_schedule=RTCAttentionSchedule[self.settings.prefix_schedule.upper()],
        )
        policy.config.rtc_config = self.rtc_config
        policy.init_rtc_processor()
        policy.eval()
        policy.requires_grad_(False)  # Inference: no parameter gradients/updates.
        self.reset()

    def reset(self):
        self.policy.reset()
        self.policy.rtc_processor.reset_tracker()
        self.queue = ActionQueue(self.rtc_config)
        self.pending = None
        self.expected_step = 0
        self.next_query_step = 0
        self.active_query_step = None
        self.chunk_trace = []
        self.action_trace = []
        self.normalized_chunks = []
        self.controller_chunks = []

    def _query(self, batch, step):
        if self.pending is not None:
            raise RuntimeError('Cannot overwrite an uncommitted RTC chunk')
        before = self.queue.get_action_index()
        left = self.queue.get_left_over()
        if left is not None:
            left = left.detach().clone().unsqueeze(0)
        delay = self.settings.delay_steps if left is not None else 0
        if left is not None and left.shape[1] < max(delay, self.settings.prefix_steps):
            raise RuntimeError('Insufficient previous prefix for the scheduled RTC query')
        started = time.perf_counter()
        # Stock RTC internally enables autograd for action guidance. An outer
        # inference_mode would prevent it; no_grad still permits enable_grad.
        with torch.inference_mode(False), torch.no_grad(), torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'
        ):
            chunk = self.policy.predict_action_chunk(
                batch, prev_chunk_left_over=left, inference_delay=delay,
                execution_horizon=self.settings.prefix_steps,
            )
            if chunk.shape != (1, self.horizon, 6) or not torch.isfinite(chunk).all():
                raise ValueError('Expected finite normalized RTC actions [1,H,6]')
            original = chunk.detach().clone()
            processed = self.postprocessor(chunk.detach().clone())
            if processed.shape != original.shape or not torch.isfinite(processed).all():
                raise ValueError('Expected finite postprocessed RTC actions [1,H,6]')
            processed = processed.detach().clone()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        latency = time.perf_counter()-started
        self.normalized_chunks.append(original[0].float().cpu().numpy().copy())
        self.controller_chunks.append(processed[0].float().cpu().numpy().copy())
        self.chunk_trace.append(dict(
            query_step=step, available_step=step+delay, delay_steps=delay,
            prefix_steps=self.settings.prefix_steps,
            leftover_steps=0 if left is None else left.shape[1],
            guidance_applied=left is not None, inference_wall_s=latency,
            previous_queue_index=before,
        ))
        self.pending = dict(original=original[0], processed=processed[0],
                            query_step=step, ready_step=step+delay,
                            delay=delay, previous_queue_index=before)
        self.next_query_step = step+self.settings.action_steps

    def _commit(self, step):
        p = self.pending
        if p is None or step < p['ready_step']:
            return
        if step != p['ready_step']:
            raise RuntimeError('Stale RTC chunk: simulated availability timestep missed')
        consumed = self.queue.get_action_index()-p['previous_queue_index']
        if consumed != p['delay']:
            raise RuntimeError('RTC queue consumption differs from declared simulated delay')
        self.queue.merge(p['original'], p['processed'], p['delay'], p['previous_queue_index'])
        self.active_query_step = p['query_step']
        self.pending = None

    def select_action(self, batch, step):
        if type(step) is not int or step != self.expected_step:
            raise ValueError('RTC requires consecutive simulation timesteps starting at zero')
        self._commit(step)
        if step == self.next_query_step:
            self._query(batch, step)
            self._commit(step)
        action = self.queue.get()
        if action is None:
            raise RuntimeError('RTC queue exhausted; do not hold/repeat a stale action silently')
        index = step-self.active_query_step
        if not 0 <= index < self.horizon:
            raise RuntimeError('RTC action timestamp outside its prediction horizon')
        self.action_trace.append(dict(step=step, query_step=self.active_query_step, chunk_index=index))
        self.expected_step += 1
        return action.unsqueeze(0)
