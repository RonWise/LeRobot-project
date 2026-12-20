"""Bounded encoder feedback for the local HOME move only."""
from collections import deque
import time

import numpy as np

from ..embodiment import RAD_PER_TICK
from .core import check_home_positions, home_limits, joint_envelope, require_home


class HomeSettleTimeout(TimeoutError):
    """The settling deadline expired. Separate this from bus and motion timeouts."""

    def __init__(self, readings, writes, detail=""):
        super().__init__("HOME did not settle within tolerance" + (f". {detail}" if detail else ""))
        self.readings = tuple(readings)
        self.writes = writes


def _native(b, ticks):
    value = b.from_ticks(ticks)
    # The driver truncates and can land one count low after a float round trip.
    low = b.mapping.driver_command(value)[1]["encoder_ticks"] < ticks
    value += np.where(low, np.sign(b.mapping.scale) * 1e-9, 0.)
    if not np.array_equal(b.mapping.driver_command(value)[1]["encoder_ticks"], ticks):
        raise ValueError("Unrepresentable HOME setpoint")
    return value


def envelope(b, c, urdf, start, target, tracking, *, route=None):
    """Integer limits for moving toward HOME and a single temporary correction."""
    ticks = b.mapping.encoder_ticks
    origin, aim = np.rint(ticks(np.stack((start, target)))).astype(int)
    if not np.array_equal(b.mapping.driver_command(target)[1]["encoder_ticks"], aim):
        raise ValueError("HOME must be on the encoder lattice")
    unit = RAD_PER_TICK / np.abs(b.mapping.scale)
    speed = np.minimum(home_limits(c, "max_speed") / c["fps"], tracking / 2)
    stride = np.floor(speed / unit + 1e-9).astype(int)
    if np.any((stride == 0) & (origin != aim)):
        raise ValueError("HOME speed is below one encoder count per cycle")
    # Keep every requested count in both hardware and URDF ranges and within
    # the local trim budget. A checked route defines its own approach path.
    # Invert the complete boundary, including the MPlib angular correction.
    lo, hi = ticks(b.native(joint_envelope(b, c, urdf).T))
    travel = np.floor(home_limits(c, "max_displacement") / unit).astype(int)
    margin = np.floor(tracking / unit).astype(int)
    # Only the supervised empty-gripper VLA return can trim toward closing.
    # Stay above the calibrated stop and never enlarge the tracking window.
    close_trim = route is not None and c.get("empty_gripper_trim") is True and origin[5] > aim[5]
    margin[5] = min(margin[5], int(np.floor(1.1 / unit[5]))) if close_trim else 0
    center = origin if route is None else aim
    lower = np.maximum.reduce((np.ceil(lo).astype(int), center - travel, aim - margin))
    upper = np.minimum.reduce((np.floor(hi).astype(int), center + travel, aim + margin))
    # A fully closed gripper can be exactly on a physical stop.
    upper[5] = aim[5]
    if not close_trim:
        lower[5] = aim[5]
    elif lower[5] >= aim[5]:
        raise ValueError("No gripper trim room above the calibrated stop")
    if np.any(lower > aim) or np.any(upper < aim):
        raise ValueError("HOME outside feedback envelope")
    return origin, aim, stride, margin, lower, upper


def preview(b, c, urdf, start, target, tracking, *, route=None):
    _, aim, stride, _, lower, upper = envelope(b, c, urdf, start, target, tracking, route=route)
    return dict(target_ticks=aim.tolist(), max_step_ticks=stride.tolist(),
                temporary_min_ticks=lower.tolist(), temporary_max_ticks=upper.tolist(),
                restore_training_target=True)


def drive(b, c, urdf, start, target, path, tracking, tolerance, measure, send,
          read_goal, sink, stop, *, route=None, already_targeted=False, window_issue=None):
    """Follow the nominal path at most as fast as measured position permits."""
    from .core import StopRequested
    origin, aim, stride, margin, low, high = envelope(b, c, urdf, start, target, tracking, route=route)
    period = 1 / c["fps"]
    limit = np.floor(tracking * np.abs(b.mapping.scale) / RAD_PER_TICK).astype(int)
    reference = np.rint(b.mapping.encoder_ticks(path)).astype(int)
    reference[-1] = aim
    last = origin.copy()
    writes = 0

    def check_goal(expected):
        if stop():
            raise StopRequested("Stop before HOME goal verification")
        actual = read_goal()
        if not np.array_equal(actual, expected):
            raise ValueError(f"HOME goal readback mismatch: {actual} vs {expected}")

    def sample():
        q, stamp = measure()
        if route is not None:
            route.check(q)
        actual = np.rint(b.mapping.encoder_ticks(q)).astype(int)
        if np.any(np.abs(last - actual) > limit):
            sink.emit("home_tracking_error", measured=q, held_ticks=last)
            raise ValueError("HOME tracking error exceeds limit")
        return q, actual, stamp

    def advance(wanted, q, actual, stamp, stage):
        nonlocal last, writes
        # The previous command is already inside this interval. If the arm
        # lags, pause individual axes. Never accumulate missed time steps.
        step = stride if stage == "approach" else np.minimum(stride, 1)
        lo = np.maximum(last - step, actual - limit)
        hi = np.minimum(last + step, actual + limit)
        nxt = np.clip(wanted, lo, hi)
        if np.array_equal(nxt, last) and writes:
            return
        goal = target if np.array_equal(nxt, aim) else _native(b, nxt)
        applied = b.from_ticks(nxt)
        check_home_positions(b, c, urdf, np.stack((goal, applied)))
        if np.any(np.abs(goal - q) > tracking):
            raise ValueError("HOME next command exceeds tracking limit")
        if route is not None:
            route.check(np.stack((applied, (applied + q) / 2)))
        send(goal, q, stamp, writes, stage)
        last = nxt
        writes += 1

    # Limit elapsed time even on a stuck joint or a dropped command.
    deadline = time.perf_counter() + 2 * len(path) * period + 2
    i = 0
    if already_targeted:
        # A previous return ended at the correct register targets. Avoid
        # walking the held joints back to their loaded encoder positions.
        check_goal(aim)
        last = aim.copy()
        # Explicitly command HOME even when an earlier run left the same goal.
        # Apply the same tracking, age and clearance checks as a moving approach.
        q, actual, stamp = sample()
        advance(aim, q, actual, stamp, "approach")
        # Both routes verify the new command at the common check below.
        i = len(path)
    progress_deadline = time.perf_counter() + 2
    while i < len(path) or not np.array_equal(last, aim):
        q, actual, stamp = sample()
        if time.perf_counter() >= deadline:
            raise TimeoutError("HOME approach stalled")
        wanted = reference[min(i, len(path)-1)]
        advance(wanted, q, actual, stamp, "approach")
        if route is None or np.array_equal(last, wanted):
            i += 1
            progress_deadline = time.perf_counter() + 2
        elif time.perf_counter() >= progress_deadline:
            raise TimeoutError("HOME route stalled on a tracking bound")
        time.sleep(period)

    check_goal(aim)
    # Only a steady residual can initiate a correction. Stop advancing each
    # axis once within tolerance. Restore exact training counts before scoring.
    history = []
    recent = deque(maxlen=5)
    correction = None
    stable = 0
    deadline = time.perf_counter() + 2
    while time.perf_counter() < deadline:
        q, actual, stamp = sample()
        error = q - target
        inside = np.abs(error) <= tolerance
        if correction is None or not correction.any():
            recent.append(q.copy())
            sink.emit("home_settle", measured=q, error=error)
            stable = stable + 1 if inside.all() else 0
            if correction is None:
                history.append(actual)
                if len(history) >= 5:
                    stationary = np.ptp(history[-5:], axis=0) <= 1
                    active = (~inside) & stationary & (margin > 0) & (stride > 0)
                    active[5] &= actual[5] > aim[5]  # never open to compensate
                    if stationary.all() and active.any():
                        correction = np.where(active, np.sign(aim - actual), 0)
                        deadline = time.perf_counter() + (2 * int(margin.max()) + 6) * period + 2
                        sink.emit("home_residual", measured=q, error=error, direction=correction.copy())
            # Keep the precision trim when possible. Once no trim is pending,
            # score the actual held position here, not via a timeout exception.
            if len(recent) == 5 and (correction is None or not correction.any()):
                accepted = stable >= 5 if window_issue is None else window_issue(recent) is None
                if accepted:
                    check_goal(aim)
                    require_home(b, q, c)
                    return start, q, writes
        else:
            stable = 0
            recent.clear()
            # One pass only. A change of error sign cannot reverse the correction.
            correction[inside | (correction * (aim - actual) <= 0)] = 0
            # A one-count trim can be blocked by either the static envelope
            # or the live tracking bound in advance(). End that axis's pass
            # before the deadline, returning via the usual checked steps.
            candidate = np.clip(last + correction, low, high)
            blocked = (correction != 0) & ((candidate == last) | (np.abs(candidate - actual) > limit))
            if blocked.any():
                sink.emit("home_trim_bound", joints=[k for k, hit in zip(b.names, blocked) if hit],
                          measured_ticks=actual, held_ticks=last, target_ticks=aim)
                correction[blocked] = 0
            wanted = np.where(correction != 0, candidate, aim)
            advance(wanted, q, actual, stamp, "trim")
            if not correction.any():
                while not np.array_equal(last, aim):
                    time.sleep(period)
                    q, actual, stamp = sample()
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("HOME setpoint restore stalled")
                    advance(aim, q, actual, stamp, "restore")
                check_goal(aim)
                deadline = time.perf_counter() + 2
        time.sleep(period)
    detail = ""
    if window_issue is not None:
        detail = window_issue(recent) or "Не завершена доводка HOME"
    elif recent:
        delta = recent[-1] - target
        outside = [f"{name} {d:+.3f} {unit} (±{tol:g})"
                   for name, d, tol, unit in zip(b.names, delta, tolerance, ["°"] * 5 + ["п. п."])
                   if abs(d) > tol]
        detail = ", ".join(outside) or "Нет пяти последовательных замеров в допуске"
    raise HomeSettleTimeout(recent, writes, detail)
