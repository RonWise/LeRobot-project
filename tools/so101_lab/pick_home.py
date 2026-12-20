"""Encoder-verified HOME for MPlib and S, with optional routed approach."""
from collections import deque
import os
import time

import numpy as np
import yaml

from openreal2sim.learning.so101.lab_deployment import core, home_feedback, runtime
from openreal2sim.learning.so101.lab_deployment.home_route import HomeRoute
from .day3_mplib import ROOT, TARGET_TICKS, calibrated_target, cli
from .vision import KEY

RESIDUAL_STATES = ("GRIPPER_RESIDUAL", "HOME_RESIDUAL")
ACCEPTED_HOME = ("VERIFIED", *RESIDUAL_STATES)


def add_relaxed_option(parser):
    parser.add_argument("--relaxed", action="store_true",
                        help="Для стабильной позы HOME и подхвата после S использовать допуск слежения. "
                             "Проверки движения, сцены и удержания сохраняются.")


def hold_limits(config):
    """The closing approach can use a larger following error than a held empty jaw."""
    limit = core.home_limits(config, "max_tracking_error")
    limit[5] = min(limit[5], 1.)
    return limit


class Cancelled(Exception):
    """Local operator declined an interactive step."""


def check_pick_start(actual, initial, config, residual, stage):
    """Keep the original HOME window across camera, bus and first action."""
    if residual is None:
        core.require_settled_home(core.home_error(actual, initial, config), stage)
        return
    before, samples = residual
    if not before.allow_pick_residual or len(samples) < 6 or np.shape(initial) != (6,) or not np.allclose(
            initial, before.nominal, atol=1e-5, rtol=0):
        raise ValueError(f"{stage}. Нет подтверждённых измерений для HOME этого трека")
    issue = before.window_issue([*samples, actual])
    if issue:
        ticks = np.rint(before.b.mapping.encoder_ticks(actual)).astype(int)
        raise ValueError(f"{stage}. Недопустимые показания HOME. {issue}. Энкодеры {ticks.tolist()}")
    samples.append(np.asarray(actual).tolist())


class Alignment:
    """Preview from the track endpoint, then replan from live encoders under existing hold."""

    def __init__(self, folder, profile, config, boundary, last, *, before=False, routed_cube_xy_m=None,
                 allow_pick_residual=False, relaxed=False):
        self.routed = routed_cube_xy_m is not None
        if self.routed and not before:
            raise ValueError("A routed start is only valid before motion")
        self.before = before
        self.allow_pick_residual = before and allow_pick_residual
        self.relaxed = relaxed
        self._start_samples = []
        self.b = boundary
        self.nominal = np.asarray(profile["home_target_native"], float)
        self.c = dict(config, home_native=self.nominal.tolist())
        self.urdf = cli.robot_ranges(ROOT, boundary)
        self.last = np.asarray(last, float)
        self.aim = np.rint(boundary.mapping.encoder_ticks(self.nominal)).astype(int)
        self.target = calibrated_target(profile, boundary)
        # Settled offset under load is distinct from motion or drift. Only the
        # known Day 2 return with empty jaws has a wider acceptance window.
        self.spread = core.home_limits(self.c, "settle_tolerance")
        self.acceptance = self.spread.copy()
        grip = self.b.mapping.profile["follower_calibration"]["gripper"]
        if ((not before or self.allow_pick_residual) and np.array_equal(self.aim, TARGET_TICKS)
                and (grip["range_min"], grip["range_max"]) == (2029, 2758)
                and self.spread[2] == .6 and self.spread[5] == .5):
            if relaxed:
                self.acceptance = hold_limits(self.c)
            else:
                self.acceptance[[2, 5]] = [1.2, 1.]
        self.last_ticks = boundary.mapping.encoder_ticks(self.last)
        # The replay closes the gripper at RETURN_HOME, unlike the calibrated HOME.
        if not before:
            core.require_home(boundary, np.r_[self.last[:5], self.nominal[5]], self.c)
            if abs(self.last[5]) > self.c["home_gripper_tolerance_percent"]:
                raise ValueError("Expected the closed gripper at the end of the pick track")
        if self.routed:
            pickup = np.asarray(routed_cube_xy_m, float)
            if pickup.shape != (2,) or not np.isfinite(pickup).all():
                raise ValueError("Require calibrated cube XY for routed start")
        else:
            scene = yaml.safe_load((folder / "scene.yaml").read_text())["local"][KEY]
            objects = scene["simulation"]["object_placements"]
            pickup = np.asarray(objects["blue_cube"]["position"][:2])
            drop = np.add(objects["red_plate"]["position"][:2], scene["release_offset_xy_m"])
        # Enclose the 40 mm cube at either planned location at any yaw.
        # The plate is 0.5 mm high. Actual placement still needs operator oversight.
        radius = np.sqrt(2.) * 20 + (4. if self.routed else 0.)  # allow the pose recheck tolerance
        boxes = [[[x-radius, y-radius, 0.], [x+radius, y+radius, 40.5]]
                 for x, y in ([pickup * 1000] if before else [pickup * 1000, drop * 1000])]
        self.scene = dict(frame="base_link", surface_z_mm=.5, boxes_mm=boxes)

    def plan(self, start):
        if self.before:
            core.require_settled_home(core.home_error(start, self.last, self.c), "до подвода HOME")
        else:
            core.require_home(self.b, start, dict(self.c, home_native=self.last.tolist()))
        # Local budget is independent of the larger travel allowed by routed HOME.
        if not self.routed:
            core.home_plan(self.b, self.c, self.urdf, start, self.target)
        route = HomeRoute(ROOT, self.b, dict(self.scene, start_native=start.tolist()))
        path, tracking, tolerance = route.plan(self.b, self.c, self.urdf, start, self.target)
        return route, path, tracking, tolerance

    def preview(self):
        ticks = self.b.mapping.driver_command(self.last)[1]["encoder_ticks"]
        start = self.last.copy() if self.before else self.b.from_ticks(ticks)
        route, path, tracking, tolerance = self.plan(start)
        bounds = home_feedback.preview(self.b, self.c, self.urdf, start, self.target, tracking, route=route)
        return dict(nominal_native=self.nominal.tolist(), quantized_native=self.target.tolist(),
                    last_native=self.last.tolist(), nominal_steps=len(path), clearance=route.clearance,
                    tolerance=tolerance.tolist(), acceptance_native=self.acceptance.tolist(),
                    relaxed=self.relaxed, **bounds)

    def run(self, session, out):
        # Caller holds the device lock. Post-replay runs within the video recording.
        def stop():
            return os.path.lexists(session / "STOP")
        if stop():
            raise core.StopRequested("STOP before HOME")
        robot = runtime.make_robot(dict(self.c, cameras={}), session, self.b)
        sink = cli.sink_at(out / "home.jsonl")
        try:
            # Connect passively. Only explicit start alignment may arm an unpowered hold.
            runtime.connect(robot, armed=False, c=self.c, sink=sink, stop=stop)
            result = self.align(robot, sink, stop)
            core.write(out / "home.json", result)
            return result
        except BaseException as exc:
            core.write(out / "home.json", dict(state="UNCONFIRMED", error=repr(exc)))
            raise
        finally:
            try:
                runtime.cleanup(robot, False, sink)
            finally:
                sink.close()

    def window_issue(self, readings):
        """Check each observation against HOME and bound drift over the whole sequence."""
        if self.before and not self.allow_pick_residual:
            return "Старт требует точной HOME"
        q = np.asarray(readings, dtype=float)
        if q.ndim != 2 or q.shape[1] != 6 or len(q) < 5 or not np.isfinite(q).all():
            return "Недостаточно корректных измерений HOME"
        low, high = self.nominal - self.acceptance, self.nominal + self.acceptance
        minimum, maximum = q.min(axis=0), q.max(axis=0)
        # Use the configured single-sided tolerance for the total spread, not
        # the change from the previous sample (which would allow gradual drift).
        for i, name in enumerate(self.b.names):
            if minimum[i] < low[i]-1e-8 or maximum[i] > high[i]+1e-8:
                return (f"{name} от {minimum[i]:.3f} до {maximum[i]:.3f}, "
                        f"допустимо от {low[i]:.3f} до {high[i]:.3f}")
            span = maximum[i] - minimum[i]
            if span > self.spread[i]+1e-8:
                return f"{name}, разброс {span:.3f} превышает {self.spread[i]:g}"
        return None

    def window_status(self, readings):
        """Report residuals over the whole accepted window, including the last read."""
        outside = np.any(np.abs(np.asarray(readings) - self.nominal) > self.spread, axis=0)
        if outside[:5].any():
            return "HOME_RESIDUAL"
        return "GRIPPER_RESIDUAL" if outside[5] else "VERIFIED"

    def check_start(self, actual, target, stage):
        """Continue this approach's six readings through preview and the first write."""
        window = (self, self._start_samples) if self.allow_pick_residual else None
        check_pick_start(actual, target, self.c, window, stage)

    def final_home_status(self, home, late):
        """A later photograph cannot promote a residual to a verified HOME."""
        if home["state"] not in ACCEPTED_HOME:
            return "DRIFT"
        samples = [*home["settle_samples_native"], late["measured_native"]]
        if self.window_issue(samples):
            return "DRIFT"
        return self.window_status(samples)

    def align(self, robot, sink, stop):
        self._start_samples.clear()
        b, c = self.b, self.c
        recent = deque(maxlen=5)
        max_age = min(c["max_action_age_s"], 2 / c["fps"])

        def read(register):
            if stop():
                raise core.StopRequested("STOP during HOME")
            values = robot.bus.sync_read(register, normalize=False)
            if set(values) != set(b.names):
                raise ValueError("Incomplete HOME register read")
            return np.array([values[k] for k in b.names])

        def held():
            for reg, expected in (("Torque_Enable", 1), ("Operating_Mode", 0), ("Lock", 1)):
                if not np.all(read(reg) == expected):
                    raise ValueError(f"Existing hold not confirmed: {reg}")
            return read("Goal_Position")

        def measure():
            stamp = time.perf_counter()
            q = b.from_ticks(read("Present_Position"))
            core.command_gate(q, c["absolute_limits_native"], age=time.perf_counter()-stamp,
                              max_age=max_age, stopped=stop())
            core.check_home_positions(b, c, self.urdf, q)
            recent.append(q.copy())
            return q, stamp

        def send(goal, measured, stamp, index, stage):
            sent = runtime.send_checked(robot, b, b.action(goal), c, stamp, max_age, stop, exact=True)
            sink.emit("home_step", step=index, stage=stage, measured=measured, requested=goal, sent=sent)
            if not np.allclose(b.vector(sent), goal, atol=1e-8, rtol=0):
                raise ValueError("Unexpected clipping during HOME")

        if self.before and np.all(read("Torque_Enable") == 0):
            # Reject a changed start before setup and again before enabling hold.
            start, _ = measure()
            route, _, _, tolerance = self.plan(start)
            runtime.configure_hold(robot, c, sink, stop,
                                   lambda q: route.verify_start(q, tolerance), boundary=b)
        goal = held()
        # The stock float32 action may land on either side of one integer boundary.
        if not self.before and not np.all(np.abs(goal - self.last_ticks) <= 1.0001):
            raise ValueError("Held goal differs from the last replay command")
        start, _ = measure()
        if self.before:
            # Do not take over a moving arm or a stale, distant servo target.
            core.require_home(b, start, dict(c, home_native=b.from_ticks(goal)))
        route, path, tracking, tolerance = self.plan(start)
        sink.emit("home_start", measured=start, previous_ticks=goal, target_ticks=self.aim,
                  target=self.nominal, clearance=route.clearance)
        use_window = not self.before or self.allow_pick_residual
        _, _, writes = home_feedback.drive(
            b, c, self.urdf, start, self.target, path, tracking, tolerance, measure, send,
            lambda: read("Goal_Position"), sink, stop, route=route,
            already_targeted=self.before and np.array_equal(goal, self.aim),
            window_issue=self.window_issue if use_window else None)
        if not np.array_equal(held(), self.aim):
            raise ValueError("Final HOME register mismatch")
        samples = list(recent)
        measured, _ = measure()
        samples.append(measured)
        result = core.home_error(measured, self.nominal, c)
        state = "VERIFIED"
        result["acceptance_native"] = self.acceptance.tolist()
        result["relaxed"] = self.relaxed
        if use_window:
            issue = self.window_issue(samples)
            if issue:
                raise ValueError(f"Контроль HOME. {issue}")
            state = self.window_status(samples)
            result["settle_samples_native"] = np.asarray(samples).tolist()
            if self.allow_pick_residual:
                self._start_samples = list(result["settle_samples_native"])
        else:
            core.require_settled_home(result, "перед replay" if self.before else "после replay")
        sink.emit("home_readback", state=state, **result)
        return dict(state=state, steps=writes, start_native=start.tolist(),
                    target_ticks=self.aim.tolist(), **result)
