"""Simulated LeLab response for synchronous SO-101 policy rollouts.

No device I/O. Commands remain absolute targets in URDF radians. One policy
action advances the episode once, including any extra PhysX integration.
"""
from collections import deque
import math
import numpy as np

PHYSICS_HZ = 200
CONTROL_HZ = 20
NORMAL_TICKS = PHYSICS_HZ // CONTROL_HZ
# 219 ms between reads at a repeat query, rounded to the nearest 5 ms.
QUERY_TICKS = 44
JAW_DELAY_TICKS = 16
JAW_SPEED_DEG_S = 139.570291
# The task sets jaw damping=10 and stiffness=100. Bound the PD setpoint
# error to reproduce the fitted free-space speed without forcing qpos.
JAW_ERROR_RAD = math.radians(JAW_SPEED_DEG_S) * 10 / 100


def add_response_arguments(parser):
    parser.add_argument("--policy-timing", "--policy_timing", choices=("lelab", "ideal", "wall"),
                        default="lelab", help="Repeat-query duration: 220 ms, nominal 50 ms, or measured")
    parser.add_argument("--gripper-response", "--gripper_response", choices=("lelab", "ideal"),
                        default="lelab", help="LeLab jaw lag and drive limit or original PD response")


def timing_fields(trace, gripper):
    """Keep the original 20 Hz sample index and add a separate physics clock."""
    ticks = np.asarray([row["physics_ticks"] for row in trace], dtype=np.int64)
    return dict(hold_ticks=np.asarray([row["hold_ticks"] for row in trace], dtype=np.int64),
                physics_ticks=ticks, physical_timestamp_s=np.r_[0, ticks] / PHYSICS_HZ,
                gripper_response=gripper)


def expert_response(gripper):
    """MPlib plans between physics steps. Only the jaw has a drive delay."""
    return PolicyResponse("ideal", gripper)


def planner_timing_fields(count, substeps, response):
    """Reconstruct the per-slot clock from the expert's fixed-rate protocol."""
    if substeps != count * NORMAL_TICKS or response != expert_response("lelab").settings():
        raise ValueError("Planner timing differs from the LeLab 20 Hz drive profile")
    return dict(hold_ticks=np.zeros(count, dtype=np.int64),
                physics_ticks=np.arange(1, count+1, dtype=np.int64) * NORMAL_TICKS,
                physical_timestamp_s=np.arange(count+1) * NORMAL_TICKS / PHYSICS_HZ,
                gripper_response="lelab")


def replay_response(payload, count, mode):
    """Only recorded commands need drive shaping. State replay already includes it."""
    if mode != "action" or "hold_ticks" not in payload:
        return None
    hold = np.asarray(payload["hold_ticks"])
    ticks = np.asarray(payload.get("physics_ticks"))
    if (hold.shape != (count,) or not count or hold.dtype.kind not in "iu"
            or hold[0] != 0 or np.any(hold < 0) or ticks.shape != hold.shape
            or not np.array_equal(ticks, np.cumsum(hold.astype(np.int64) + NORMAL_TICKS))
            or np.any(np.diff(ticks.astype(np.int64)) < NORMAL_TICKS)):
        raise ValueError("Invalid SO-101 replay timing")
    return PolicyResponse("ideal", str(payload["gripper_response"]))


class PolicyResponse:
    def __init__(self, timing, gripper):
        if timing not in ("lelab", "ideal", "wall") or gripper not in ("lelab", "ideal"):
            raise ValueError("Invalid SO-101 timing or gripper response")
        self.timing = timing
        self.gripper = gripper
        self.reset()

    def reset(self):
        self.previous = None
        self.queue = deque()
        self.last_hold = 0
        self.remaining = 0
        self.ticks = 0

    def settings(self):
        return dict(policy_timing=self.timing, gripper_response=self.gripper, physics_hz=PHYSICS_HZ,
                    query_extra_ticks=QUERY_TICKS-NORMAL_TICKS if self.timing == "lelab" else None,
                    jaw_delay_ticks=JAW_DELAY_TICKS if self.gripper == "lelab" else 0,
                    jaw_speed_deg_s=JAW_SPEED_DEG_S if self.gripper == "lelab" else None)

    def hold_steps(self, index, query, wall_s):
        if not index or not query or self.timing == "ideal":
            return 0
        if self.timing == "lelab":
            return QUERY_TICKS - NORMAL_TICKS
        if not math.isfinite(wall_s) or wall_s < 0:
            raise ValueError("Invalid policy query duration")
        return max(0, round(wall_s * PHYSICS_HZ) - NORMAL_TICKS)

    def start(self, qpos, hold):
        self.remaining = hold
        if self.previous is None:
            self.previous = qpos.clone()
            if self.gripper == "lelab":
                self.queue.extend([self.previous[:, 5]] * JAW_DELAY_TICKS)

    def park(self, indices, qpos):
        """Drop pending drive commands only for the slots reset to HOME."""
        self.previous = self.previous.clone()
        self.previous[indices] = qpos[indices]
        # Queue entries can be views of a controller tensor. Never write into it.
        self.queue = deque(jaw.clone() for jaw in self.queue)
        for jaw in self.queue:
            jaw[indices] = qpos[indices, 5]

    def tick(self, target, qpos):
        if self.remaining:
            goal = self.previous
            self.remaining -= 1
        else:
            goal = target
            self.previous = target
        if self.gripper == "ideal":
            return goal
        delayed = self.queue.popleft()
        self.queue.append(goal[:, 5])
        drive = goal.clone()
        drive[:, 5] = qpos[:, 5] + (delayed - qpos[:, 5]).clamp(-JAW_ERROR_RAD, JAW_ERROR_RAD)
        return drive

    def before_substep(self, base):
        ctrl = base.agent.controller
        if base.gpu_sim_enabled and self.gripper == "lelab":
            base.scene.px.gpu_fetch_articulation_qpos()
        ctrl.set_drive_targets(self.tick(ctrl.applied_action, ctrl.qpos))
        if base.gpu_sim_enabled:
            base.scene.px.gpu_apply_articulation_target_position()

    def step(self, env, action, *, index, query, wall_s):
        return self.advance(env, action, index=index, hold=self.hold_steps(index, query, wall_s),
                            step_fn=env.step)

    def advance(self, env, action, *, index, hold, step_fn):
        """Integrate an exact number of recorded or predicted extra ticks before action."""
        base = env.unwrapped
        if index == 0:
            self.reset()
        self.last_hold = hold
        if (base._sim_freq != PHYSICS_HZ or base._sim_steps_per_control != NORMAL_TICKS
                or base.num_envs < 1 or base.control_mode != "pd_joint_pos"):
            raise ValueError("Expected SO-101 with pd_joint_pos at 200/20 Hz")
        if base.num_envs > 1 and tuple(action.shape) != (base.num_envs, 6):
            raise ValueError("Expected one six-joint command per slot")
        self.start(base.agent.robot.get_qpos(), hold)
        try:
            # One normal env.step preserves recorder, terminal and contact
            # accounting. All extra substeps use the previous clamped target.
            if hold or self.gripper == "lelab":
                base._policy_response = self
                base._sim_steps_per_control += hold
            result = step_fn(action)
            self.previous = base.agent.controller.applied_action.clone()
            self.ticks += NORMAL_TICKS + hold
            return result
        finally:
            base._policy_response = None
            base._sim_steps_per_control = NORMAL_TICKS
