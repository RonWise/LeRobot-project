"""VLA target projection and feedback monitoring. No robot I/O or observation repair."""
import numpy as np

from ..contract import JOINTS


def effective_bounds(boundary, bounds):
    """Intersect the active session with the follower's calibrated integer range."""
    limits = np.asarray(bounds, dtype=float)
    if (limits.shape != (6, 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError("Invalid clip bounds")
    calibration = boundary.mapping.profile["follower_calibration"]
    low = np.array([calibration[k]["range_min"] for k in JOINTS], float)
    high = np.array([calibration[k]["range_max"] for k in JOINTS], float)
    if np.any(high <= low) or any(calibration[k]["drive_mode"] for k in JOINTS):
        raise ValueError("Unsupported calibration for clip mode")
    scale = np.array([4095/360]*5 + [(high[5]-low[5])/100])
    origin = (low+high)/2
    origin[5] = low[5]
    lower = np.maximum(limits[:, 0], (low-origin)/scale)
    upper = np.minimum(limits[:, 1], (high-origin)/scale)
    # LeRobot truncates encoder coordinates. A fractional minimum must round inward.
    min_ticks = np.ceil(lower*scale + origin - 1e-9)
    lower = np.maximum(lower, (min_ticks-origin)/scale)
    def ticks(q):
        return boundary.mapping.driver_command(q)[1]["encoder_ticks"]
    needs_margin = ticks(lower) < min_ticks
    lower[needs_margin] += 1e-10
    if np.any(lower >= upper) or np.any(ticks(lower) < min_ticks) or np.any(ticks(upper) > high):
        raise ValueError("No usable calibrated interval for clip mode")
    return lower, upper


class PolicyClip:
    """Track only extra session clipping, independently for each axis and side."""
    def __init__(self, boundary, config):
        self.lower, self.upper = effective_bounds(boundary, config['absolute_limits_native'])
        self.boundary = boundary
        self.warning_after = config.get("K", 20)
        self.first_warning = None
        self.steps = 0
        self.last = np.zeros(6, dtype=int)
        self.counts = np.zeros(6, dtype=int)
        self.longest = np.zeros(6, dtype=int)
        self.peak = np.zeros(6)
        self.frames = 0

    def project_policy(self, native, record):
        values = np.asarray(native, dtype=float).copy()
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Invalid policy target")
        values[5] = np.clip(values[5], 0., 100.)
        return self.project(self.boundary.action(values), record)

    def project(self, target, record):
        # The input already has the stock gripper conversion to 0..100.
        values = self.boundary.vector(target)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("Invalid policy target")
        limited = np.clip(values, self.lower, self.upper)
        correction = limited-values
        side = np.sign(values-limited).astype(int)
        streak = side * np.where(np.sign(self.last) == side, np.abs(self.last)+1, 1)
        record["limit_correction_native"] = self.boundary.action(correction)
        record["limit_streak"] = dict(zip(JOINTS, np.abs(streak).tolist()))
        record["limit_target_native"] = self.boundary.action(limited)
        # Saturation alone is not a feedback failure. Continue sending the
        # bounded target while checking actual motion on the independent path.
        warning = np.flatnonzero(np.abs(streak) == self.warning_after + 1)
        if warning.size:
            record["saturation_warning"] = dict(
                index=self.steps, limit_streak=record["limit_streak"],
                axes={JOINTS[j]: ("upper" if streak[j] > 0 else "lower") for j in warning})
            if self.first_warning is None:
                self.first_warning = record["saturation_warning"]
        self.pending = (streak, correction)
        return record["limit_target_native"].copy()

    def accepted(self):
        # Called only after a successful send (or a fully validated dry step).
        self.last, correction = self.pending
        self.steps += 1
        active = self.last != 0
        self.frames += int(active.any())
        self.counts += active
        self.longest = np.maximum(self.longest, np.abs(self.last))
        self.peak = np.maximum(self.peak, np.abs(correction))

    def stats(self):
        return dict(frames=self.frames, warning_after=self.warning_after, first_warning=self.first_warning,
                    counts=dict(zip(JOINTS, self.counts.tolist())),
                    longest=dict(zip(JOINTS, self.longest.tolist())),
                    max_abs_correction=dict(zip(JOINTS, self.peak.tolist())))


class TrackingStop(RuntimeError):
    """Previous targets have not produced the expected response."""


class MotionFeedback:
    """Detect lack of encoder progress independently of the size of normal servo lag."""

    window_s = 1.0
    fast_window_s = .30

    def __init__(self, config, sink, boundary):
        from .core import home_limits
        self.sink = sink
        self.tolerance = (home_limits(config, "max_tracking_error") if "home_motion" in config
                          else np.array([1.5]*5 + [1.0]))
        self.close_tolerance = max(self.tolerance[-1], config.get("home_gripper_tolerance_percent", 2.0))
        grip = boundary.mapping.profile["follower_calibration"]["gripper"]
        self.tick = np.array([360/4095]*5 + [100/(grip["range_max"] - grip["range_min"])])
        self.pending = [None] * len(JOINTS)
        self.large_since = [None] * len(JOINTS)
        self.previous = None
        self.stationary_since = None
        self.last_reading = None
        self.closing_from = None
        self.contact_logged = False

    def sent(self, target, measured, now):
        # Record the goal returned by the driver, including any relative clipping.
        self.previous = (np.array(target, float), np.array(measured, float), now)
        if target[-1] < measured[-1]:
            if self.closing_from is None:
                self.closing_from = measured[-1]
        else:
            self.closing_from = None
            self.contact_logged = False

    def check(self, measured, now):
        if self.previous is None:
            return
        goal, start, stamp = self.previous
        if not np.array_equal(self.last_reading, measured):
            self.stationary_since = now
            self.last_reading = np.array(measured, copy=True)
        all_still = now - self.stationary_since >= self.window_s
        for i, name in enumerate(JOINTS):
            value = measured[i]
            error = goal[i] - value
            closing = name == "gripper" and error < 0
            limit = self.close_tolerance if closing else self.tolerance[i]
            if abs(error) <= limit:
                self.pending[i] = None
                self.large_since[i] = None
                continue
            direction = np.sign(error)
            ref = self.pending[i]
            large = abs(error) > 2*limit
            if ref is None or ref[1] != direction:
                # Include motion between the write and the very first feedback.
                moved = direction * (value - start[i]) >= 2*self.tick[i] - 1e-8
                self.pending[i] = (value, direction, now if moved else stamp)
                self.large_since[i] = None
                if large:
                    large_at_write = direction * (goal[i] - start[i]) > 2*limit
                    self.large_since[i] = stamp if large_at_write and not moved else now
                continue
            # A moving joint can lag a changing goal indefinitely. Restart only
            # on progress toward the command (two ticks to reject one-tick jitter).
            progress = direction * (value - ref[0])
            if progress >= 2*self.tick[i] - 1e-8:
                self.pending[i] = (value, direction, now)
                self.large_since[i] = now if large else None
                continue
            # A spike cannot borrow time from an earlier, smaller tracking error.
            # Conversely, dropping below the fast threshold must not buy another
            # full second for a joint that is still outside its normal tolerance.
            if not large:
                self.large_since[i] = None
            elif self.large_since[i] is None:
                self.large_since[i] = now
            # Subtracting large monotonic timestamps can turn .300 s into
            # .299999999999 s and delay the stop by one control tick.
            no_progress = round(now - ref[2], 9)
            large_duration = 0. if self.large_since[i] is None else round(now - self.large_since[i], 9)
            if large_duration >= self.fast_window_s:
                reason, duration, window = "large_error", large_duration, self.fast_window_s
            elif all_still and no_progress >= self.fast_window_s:
                reason, duration, window = "all_still", no_progress, self.fast_window_s
            elif no_progress >= self.window_s:
                reason, duration, window = "no_progress", no_progress, self.window_s
            else:
                continue
            details = dict(joint=name, measured=float(value), goal=float(goal[i]), initial_measurement=float(ref[0]),
                           error=float(error), tolerance=float(limit), duration_s=duration, window_s=window, all_still=all_still,
                           reason=reason, no_progress_s=no_progress, large_error_s=large_duration)
            # Contact can prevent full closure. Require evidenced closing travel;
            # an initially stuck gripper and every opening request remain monitored.
            if closing and self.closing_from is not None and self.closing_from - value > limit:
                if not self.contact_logged:
                    self.sink.emit("possible_gripper_contact", **details)
                    self.contact_logged = True
                continue
            self.sink.emit("tracking_stop", **details)
            raise TrackingStop(f"{name}: tracking error {error:+.3f}, {reason} for {duration:.3f}s")
