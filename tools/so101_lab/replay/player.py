"""Keep the LeRobot 0.4.4 replay loop, instrument its SO101 boundary."""

import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from openreal2sim.learning.so101.lab_deployment.core import (
    StopRequested,
    command_gate,
    require_home,
    home_limits,
)
from openreal2sim.learning.so101.lab_deployment.runtime import camera_observation
from .tracks import names


class GuardedReplay:
    """HF reads the measured pre-action state once per step. No IK, no new controller."""

    def __init__(self, robot, b, c, q, u, sink, stop, *, connect=None, video=None):
        self.robot, self.b, self.c, self.q, self.u = robot, b, c, q, u
        self.sink, self.stop, self.start, self.video = sink, stop, connect, video
        self.index = 0
        self.ready = False
        self.samples = []
        # OfflineFollower only checks the HF command stream. No measured dynamics.
        self.monitor = not isinstance(robot, OfflineFollower)
        self.outside = np.zeros(6, dtype=bool)
        self.still = np.zeros(6, dtype=bool)
        self.final_readback = None
        if self.monitor:
            self.tolerance = home_limits(c, "max_tracking_error")
            self.anchor = None

    def track(self, measured, *, final=False):
        """Compare pre-command encoders to source feedback and the last goal actually sent."""
        if not self.monitor:
            return
        i = self.index
        reference = self.q[min(i, len(self.q) - 1)]
        if i == 0:
            self.anchor = measured.copy()
            self.anchor_ref = reference.copy()
            return
        # The source contains pre-command states. A fast follower can already be
        # at the previous goal. Never use a future (as yet unsent) goal here.
        goal = self.samples[-1][3]
        lo, hi = np.minimum(reference, goal), np.maximum(reference, goal)
        error = measured - np.clip(measured, lo, hi)
        outside = np.abs(error) > self.tolerance
        # Detect a frozen individual axis even during a moving trajectory.
        changed = measured != self.anchor
        self.anchor[changed] = measured[changed]
        self.anchor_ref[changed] = reference[changed]
        expected = reference - self.anchor_ref
        requested = goal - self.anchor
        still = ((np.abs(expected) > self.tolerance) & (np.abs(requested) > self.tolerance)
                 & (expected * requested > 0))
        failed = (outside & (self.outside | final)) | (still & (self.still | final))
        self.outside, self.still = outside, still
        if outside.any() or still.any() or final:
            self.sink.emit("tracking", step=i, final=final, measured=measured, reference=reference,
                           previous_goal=goal, goal_error=measured-goal, error=error, tolerance=self.tolerance,
                           stationary=still.tolist(), failed=failed.tolist())
        if failed.any():
            joints = [self.b.names[j] for j in np.flatnonzero(failed)]
            raise StopRequested(f"Replay tracking failed at step {i}: {joints}")

    def verify_final(self):
        if self.stop():
            raise StopRequested("STOP before final replay readback")
        self.read_at = time.perf_counter()
        q = self.robot.bus.sync_read("Present_Position")
        measured = np.array([q[name] for name in self.b.names], dtype=float)
        self.gate(measured)
        self.final_readback = measured.tolist()
        self.track(measured, final=True)

    def connect(self):
        if self.start is not None:
            self.start()

    def disconnect(self):
        # The owner in cli.py always cleans up, including a failed connect.
        pass

    def gate(self, value):
        command_gate(
            value,
            self.c["absolute_limits_native"],
            age=time.perf_counter() - self.read_at,
            max_age=self.c["max_action_age_s"],
            stopped=self.stop(),
        )

    def get_observation(self):
        if self.stop():
            raise StopRequested("STOP before observation")
        self.ready = False
        self.read_at = time.perf_counter()
        if self.video is not None:
            obs, stamps = camera_observation(self.robot, self.c)
            self.sink.emit("camera_pair", step=self.index, camera_receive_s=stamps)
        else:
            obs = self.robot.get_observation()
        self.measured = self.b.vector(obs)
        self.gate(self.measured)
        if self.index == 0:
            require_home(self.b, self.measured, dict(self.c, home_native=self.q[0]))
        self.track(self.measured)
        if self.video is not None:
            self.video.capture(obs)
        self.ready = True
        return obs

    def send_action(self, action):
        if not self.ready or self.index >= len(self.u):
            raise RuntimeError("Missing observation or repeated command")
        self.ready = False
        i = self.index
        value = self.b.vector(action)
        if set(action) != set(names()) or not np.array_equal(value, self.u[i]):
            raise ValueError(f"HF command differs from validated row {i}")
        self.gate(value)
        sent_at = time.perf_counter()
        # Stock SO101Follower reads the bus again and may limit a relative step.
        # As in HOME, abort before writing any modified command or after STOP.
        with ExitStack() as stack:
            if self.start is not None:
                write_goal = self.robot.bus.sync_write

                def checked_write(register, values, *args, **kwargs):
                    if register != "Goal_Position" or set(values) != set(self.b.names):
                        raise ValueError("Unexpected replay register or joint set")
                    target = [values[k] for k in self.b.names]
                    if not np.allclose(target, value, atol=1e-8, rtol=0):
                        raise StopRequested(f"Driver would limit command {i}")
                    self.gate(target)
                    return write_goal(register, values, *args, **kwargs)

                stack.enter_context(patch.object(self.robot.bus, "sync_write", checked_write))
            sent = self.robot.send_action(self.b.action(value))
        applied = self.b.vector(sent)
        self.index += 1
        self.samples.append((self.read_at, sent_at, self.measured.copy(), applied.copy()))
        self.sink.emit(
            "frame",
            step=i,
            read_s=self.read_at,
            send_s=sent_at,
            reference=self.q[i],
            measured=self.measured,
            request=value,
            sent=applied,
        )
        if not np.allclose(applied, value, atol=1e-5, rtol=0):
            raise StopRequested(f"Driver limited command {i}, see telemetry")
        return sent


class OfflineFollower:
    """Loop back the last sent command. No dynamics or synthetic motor readings from sim."""

    def __init__(self, b, q):
        self.obs = b.action(q[0])

    def get_observation(self):
        return self.obs.copy()

    def send_action(self, action):
        self.obs = action.copy()
        return action


def run_official(driver, ds, *, offline):
    """Inject preloaded HF data and the guarded follower without changing upstream code."""
    from lerobot.scripts import lerobot_replay as hf
    from lerobot.robots.so_follower import SO101FollowerConfig

    cfg = hf.ReplayConfig(
        robot=SO101FollowerConfig(port="offline", use_degrees=True) if offline else driver.robot.config,
        dataset=hf.DatasetReplayConfig(repo_id=ds.repo_id, root=ds.root, episode=0, fps=ds.fps),
        play_sounds=False,
    )
    with ExitStack() as stack:
        stack.enter_context(patch.object(hf, "make_robot_from_config", return_value=driver))
        stack.enter_context(patch.object(hf, "LeRobotDataset", return_value=ds))
        if offline:
            stack.enter_context(patch.object(hf, "precise_sleep", lambda *_: None))
        hf.replay(cfg)
    if driver.index != len(driver.u):
        raise RuntimeError(f"Incomplete HF replay {driver.index}/{len(driver.u)}")
    if driver.monitor:
        driver.verify_final()
