"""Simulation-clock orbit for the spectator viewer, independent of sensor cameras."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path

import numpy as np
import sapien

from mani_skill.utils.sapien_utils import look_at


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"orbit_camera.{name} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class BaseCameraTransitionConfig:
    intro_duration_s: float
    outro_duration_s: float


def _parse_base_camera_transition(value):
    prefix = 'base_camera_transition'
    if not isinstance(value, dict) or type(value.get('enabled')) is not bool:
        raise ValueError(f'orbit_camera.{prefix}.enabled must be an explicit boolean')
    fields = {'intro_duration_s', 'outro_duration_s'}
    if set(value) - fields - {'enabled'}:
        raise ValueError(f'orbit_camera.{prefix} has unknown fields')
    if not value['enabled']:
        return None
    if fields - set(value):
        raise ValueError(f'orbit_camera.{prefix} requires intro_duration_s and outro_duration_s')
    values = {name: _finite_number(value[name], f'{prefix}.{name}') for name in fields}
    if any(x <= 0 for x in values.values()):
        raise ValueError(f'orbit_camera.{prefix} durations must be positive')
    return BaseCameraTransitionConfig(**values)


@dataclass(frozen=True)
class OrbitCameraConfig:
    center: tuple[float, float, float]
    radius_m: float
    height_m: float
    initial_angle_deg: float
    angular_speed_deg_s: float
    base_camera_transition: BaseCameraTransitionConfig | None = None

    @property
    def first_pass_duration_s(self):
        speed = abs(self.angular_speed_deg_s)
        return 360 / speed if speed else None

    def pose_at(self, seconds):
        angle = math.radians((self.initial_angle_deg + self.angular_speed_deg_s * seconds) % 360)
        eye = [
            self.center[0] + self.radius_m * math.cos(angle),
            self.center[1] + self.radius_m * math.sin(angle),
            self.center[2] + self.height_m,
        ]
        return look_at(eye, self.center).sp


def _camera_vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f'orbit_camera.{name} must contain three world coordinates')
    return tuple(_finite_number(x, name) for x in value)


def _path_coefficients(values, loop):
    values = np.asarray(values, dtype=float)
    tangents = np.zeros_like(values)
    if loop:
        tangents = (np.roll(values, -1, axis=0) - np.roll(values, 1, axis=0)) / 2
    else:
        tangents[1:-1] = (values[2:] - values[:-2]) / 2
    segments = []
    for i in range(len(values) if loop else len(values) - 1):
        j = (i + 1) % len(values)
        p, q, m, n = values[i], values[j], tangents[i], tangents[j]
        segments.append([p, m, 3 * (q - p) - 2 * m - n, 2 * (p - q) + m + n])
    coefficients = np.array(segments)
    coefficients.setflags(write=False)
    return coefficients


@dataclass(frozen=True)
class WaypointCameraConfig:
    duration_s: float
    loop: bool
    position_coefficients: np.ndarray
    look_coefficients: np.ndarray

    @property
    def first_pass_duration_s(self):
        return self.duration_s

    def pose_at(self, seconds):
        seconds = _finite_number(seconds, 'time_s')
        if seconds < 0:
            raise ValueError('orbit_camera.time_s must be nonnegative')
        phase = (seconds % self.duration_s if self.loop else min(seconds, self.duration_s)) / self.duration_s
        scaled = phase * len(self.position_coefficients)
        index = min(int(scaled), len(self.position_coefficients) - 1)
        u = scaled - index
        powers = np.array([1., u, u*u, u*u*u])
        eye = powers @ self.position_coefficients[index]
        target = powers @ self.look_coefficients[index]
        return look_at(eye, target).sp


def _parse_waypoint_camera(config):
    duration = _finite_number(config['duration_s'], 'duration_s')
    if duration <= 0:
        raise ValueError('orbit_camera.duration_s must be positive')
    loop = config['loop']
    if type(loop) is not bool:
        raise ValueError('orbit_camera.loop must be an explicit boolean')
    points = config['points']
    if not isinstance(points, list) or len(points) < (3 if loop else 2):
        raise ValueError('orbit_camera.points requires at least 3 points for a loop, 2 for an open path')
    positions, targets = [], []
    for i, point in enumerate(points):
        if not isinstance(point, dict) or set(point) != {'position', 'look_at'}:
            raise ValueError(f'orbit_camera.points[{i}] requires exactly position and look_at')
        positions.append(_camera_vector(point['position'], f'points[{i}].position'))
        targets.append(_camera_vector(point['look_at'], f'points[{i}].look_at'))
    if loop and positions[0] == positions[-1] and targets[0] == targets[-1]:
        raise ValueError('orbit_camera.points must not repeat the first point at the end of a loop')
    eye = _path_coefficients(positions, loop)
    target = _path_coefficients(targets, loop)
    if not np.isfinite(eye).all() or not np.isfinite(target).all():
        raise ValueError('orbit_camera.points overflow the camera interpolation')
    # look_at uses world Z as up. Check the entire polynomial segment, not just
    # its endpoints, for a zero/vertical sightline that would make the pose singular.
    poly = np.polynomial.polynomial
    for i, delta in enumerate(target - eye):
        horizontal_squared = poly.polyadd(poly.polymul(delta[:, 0], delta[:, 0]),
                                         poly.polymul(delta[:, 1], delta[:, 1]))
        roots = poly.polyroots(poly.polyder(horizontal_squared))
        candidates = [0., 1.] + [float(r.real) for r in roots if abs(r.imag) < 1e-7 and 0 < r.real < 1]
        if min(poly.polyval(u, horizontal_squared) for u in candidates) <= 1e-10:
            raise ValueError(f'orbit_camera look_at has a zero/vertical sightline in segment {i}')
    return WaypointCameraConfig(duration, loop, eye, target)


def parse_orbit_camera_config(config):
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError('orbit_camera must be a mapping or null')
    mode = config.get('mode', 'orbit')
    if mode not in ('orbit', 'waypoints'):
        raise ValueError('orbit_camera.mode must be orbit or waypoints')
    fields = ({'duration_s', 'loop', 'points'} if mode == 'waypoints' else
              {'center', 'radius_m', 'height_m', 'initial_angle_deg', 'angular_speed_deg_s'})
    unknown = set(config) - fields - {'enabled', 'mode', 'base_camera_transition'}
    if unknown:
        raise ValueError(f'orbit_camera has unknown fields: {sorted(unknown, key=str)}')
    if type(config.get('enabled')) is not bool:
        raise ValueError('orbit_camera.enabled must be an explicit boolean')
    if not config['enabled']:
        return None
    transition = (_parse_base_camera_transition(config['base_camera_transition'])
                  if 'base_camera_transition' in config else None)
    if transition is not None and (mode != 'orbit' or config.get('angular_speed_deg_s') == 0):
        raise ValueError('orbit_camera.base_camera_transition requires a rotating orbit (not waypoints/static)')
    missing = fields - set(config)
    if missing:
        raise ValueError(f'orbit_camera is missing required fields: {sorted(missing)}')
    if mode == 'waypoints':
        return _parse_waypoint_camera(config)
    center = config['center']
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        raise ValueError('orbit_camera.center must contain three world coordinates')
    center = tuple(_finite_number(value, 'center') for value in center)
    values = {name: _finite_number(config[name], name) for name in fields - {'center'}}
    if values['radius_m'] <= 0:
        raise ValueError('orbit_camera.radius_m must be strictly positive')
    return OrbitCameraConfig(center=center, base_camera_transition=transition, **values)


def interpolate_camera_pose(start, end, fraction):
    """Quintic ease-in/out translation and shortest-arc quaternion SLERP."""
    t = _finite_number(fraction, 'base_camera_transition.fraction')
    if not 0 <= t <= 1:
        raise ValueError('orbit_camera.base_camera_transition.fraction must be in [0, 1]')
    if t == 0:
        return sapien.Pose(start.p, start.q)
    if t == 1:
        return sapien.Pose(end.p, end.q)
    u = t * t * t * (10 + t * (-15 + 6 * t))
    a, b = np.array(start.q, dtype=float), np.array(end.q, dtype=float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    dot = min(dot, 1.)
    if dot > .9995:
        q = (1 - u) * a + u * b
    else:
        angle = math.acos(dot)
        q = (math.sin((1 - u) * angle) * a + math.sin(u * angle) * b) / math.sin(angle)
    return sapien.Pose((1 - u) * start.p + u * end.p, q / np.linalg.norm(q))


def _base_camera_pose(base_env):
    sensor = base_env.scene.sensors.get('base_camera')
    if sensor is None:
        raise RuntimeError('base_camera transition requires the actual base_camera sensor')
    pose = sensor.camera.get_global_pose().sp
    if not np.isfinite(np.r_[pose.p, pose.q]).all() or np.linalg.norm(pose.q) < 1e-8:
        raise ValueError('base_camera has an invalid world pose')
    return sapien.Pose(pose.p, pose.q)


@dataclass(frozen=True)
class CameraProjection:
    normalized_intrinsic: np.ndarray
    near: float
    far: float

    @classmethod
    def from_intrinsic(cls, matrix, width, height, near, far):
        matrix = np.array(matrix, dtype=float, copy=True)
        values = [width, height, near, far]
        if (not np.isfinite(values).all() or width <= 0 or height <= 0 or not 0 < near < far
                or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                or not np.array_equal(matrix[2], [0, 0, 1]) or matrix[1, 0] != 0):
            raise ValueError('Invalid camera intrinsics, dimensions or clipping planes')
        matrix[0] /= width
        matrix[1] /= height
        matrix.setflags(write=False)
        return cls(matrix, float(near), float(far))

    @classmethod
    def from_viewer(cls, viewer):
        p = np.asarray(viewer.window.get_camera_projection_matrix())
        if p.shape != (4, 4) or not np.isfinite(p).all():
            raise ValueError('Invalid viewer projection matrix')
        # SAPIEN uses a Vulkan/OpenGL camera basis, including a negative Y scale.
        k = [[p[0, 0] / 2, -p[0, 1] / 2, (1 - p[0, 2]) / 2],
             [0, -p[1, 1] / 2, (1 - p[1, 2]) / 2], [0, 0, 1]]
        return cls.from_intrinsic(k, 1, 1, viewer.window.near, viewer.window.far)

    def apply(self, viewer):
        width, height = viewer.window.size
        k = self.normalized_intrinsic * np.array([[width], [height], [1]])
        viewer.window.set_intrinsic_parameters(self.near, self.far,
            k[0, 0], k[1, 1], k[0, 2], k[1, 2], k[0, 1])


def interpolate_camera_projection(start, end, fraction):
    t = _finite_number(fraction, 'base_camera_transition.fraction')
    if not 0 <= t <= 1:
        raise ValueError('Camera projection interpolation fraction must be in [0, 1]')
    if t == 0:
        return start
    if t == 1:
        return end
    u = t * t * t * (10 + t * (-15 + 6 * t))
    return CameraProjection.from_intrinsic(
        (1 - u) * start.normalized_intrinsic + u * end.normalized_intrinsic,
        1, 1, (1 - u) * start.near + u * end.near, (1 - u) * start.far + u * end.far)


def match_base_camera_aspect(viewer, sensor_width, sensor_height):
    # Keep the requested height; only round to whole even video pixels.
    height = max(2, 2 * round(viewer.window.size[1] / 2))
    width = max(2, 2 * round(height * sensor_width / sensor_height / 2))
    if tuple(viewer.window.size) != (width, height):
        viewer.window.resize(width, height)
        viewer.render()
        if tuple(viewer.window.size) != (width, height):
            raise RuntimeError(f'Could not resize viewer viewport to {width}x{height}')


class ViewerOrbit:
    def __init__(self, config, base_env):
        if base_env.num_envs != 1:
            raise ValueError('orbit_camera supports a single viewer environment')
        self.config = config
        self.timestep = _finite_number(base_env.control_timestep, 'control_timestep')
        if self.timestep <= 0:
            raise ValueError('orbit_camera requires a positive control_timestep')
        self.start_step = self.last_step = int(base_env.elapsed_steps.item())
        self.manual_offset = sapien.Pose()
        self.last_applied_pose = None
        self.final_seconds = None
        transition = getattr(config, 'base_camera_transition', None)
        self.base_camera_pose = _base_camera_pose(base_env) if transition is not None else None
        self.transition_phase = 'pending' if transition is not None else 'disabled'
        self.home_projection = None
        self.orbit_projection = None

    def install_projection(self, base_env, viewer):
        if self.transition_phase == 'disabled':
            return
        camera = base_env.scene.sensors['base_camera'].camera
        matrix = camera.get_intrinsic_matrix()[0].detach().cpu().numpy()
        self.home_projection = CameraProjection.from_intrinsic(
            matrix, camera.width, camera.height, camera.near, camera.far)
        match_base_camera_aspect(viewer, camera.width, camera.height)
        self.orbit_projection = CameraProjection.from_viewer(viewer)
        self.home_projection.apply(viewer)

    def set_time(self, viewer, seconds):
        if self.last_applied_pose is not None:
            current = viewer.window.get_camera_pose()
            if not np.allclose(current.to_transformation_matrix(), self.last_applied_pose.to_transformation_matrix(), atol=1e-6, rtol=0):
                # Keep manual camera-local corrections as the automatic orbit advances.
                self.manual_offset = self.manual_offset * (self.last_applied_pose.inv() * current)
        pose = self.config.pose_at(seconds) * self.manual_offset
        viewer.set_camera_pose(pose)
        self.last_applied_pose = pose

    def update(self, base_env, viewer):
        step = int(base_env.elapsed_steps.item())
        if self.transition_phase == 'returned':
            return  # Keep the home pose, allowing manual inspection after recording.
        if self.transition_phase == 'pending':
            if step != self.start_step:
                raise RuntimeError('Physics advanced before base_camera intro; run intro before episode actions')
            viewer.set_camera_pose(self.base_camera_pose)
            return
        if step < self.last_step:
            if self.transition_phase != 'disabled':
                raise RuntimeError('Reinstall base_camera transition after an environment reset')
            # Reset starts a new episode clock; startup settling is excluded on install.
            self.start_step = 0
            self.manual_offset = sapien.Pose()
            self.last_applied_pose = None
            self.final_seconds = None
        self.last_step = step
        seconds = (step - self.start_step) * self.timestep if self.final_seconds is None else self.final_seconds
        self.set_time(viewer, seconds)


def install_viewer_orbit(env, viewer, config):
    parsed = parse_orbit_camera_config(config)
    env.unwrapped._debug_planner_viewer_orbit = None
    if parsed is None:
        return
    if viewer is None:
        print('[ViewerOrbit] No viewer (headless); orbit camera is inactive.')
        return
    orbit = ViewerOrbit(parsed, env.unwrapped)
    orbit.install_projection(env.unwrapped, viewer)
    env.unwrapped._debug_planner_viewer_orbit = orbit
    orbit.update(env.unwrapped, viewer)
    if isinstance(parsed, WaypointCameraConfig):
        description = f'mode=waypoints, duration_s={parsed.duration_s}, loop={parsed.loop}, segments={len(parsed.position_coefficients)}'
    else:
        description = (f'mode=orbit, center={parsed.center}, radius_m={parsed.radius_m}, '
                       f'height_m={parsed.height_m}, angular_speed_deg_s={parsed.angular_speed_deg_s}')
    print(f'[ViewerOrbit] Enabled: {description}; clock=simulation, base_camera unchanged.')


def update_viewer_orbit(env, viewer):
    orbit = getattr(env.unwrapped, '_debug_planner_viewer_orbit', None)
    if orbit is not None and viewer is not None:
        orbit.update(env.unwrapped, viewer)


class OrbitVideoRecorder:
    """Stream rendered RGB; map simulation steps to the configured output FPS."""

    def __init__(self, base_env, output_dir, *, fps, video_format, codec, output_params):
        from openreal2sim.simulation.maniskill.scripts import rc5_unified_proxy_artifacts as artifacts

        self.fps = _finite_number(fps, 'video.fps')
        if self.fps <= 0:
            raise ValueError('orbit_camera video fps must be positive')
        if not output_dir:
            raise ValueError('Orbit recording requires --orbit_video_output_dir (provided by the unified runner)')
        self.timestep = _finite_number(base_env.control_timestep, 'control_timestep')
        if self.timestep <= 0:
            raise ValueError('Orbit recording requires a positive control_timestep')
        self.start_step = int(base_env.elapsed_steps.item())
        self.last_step = None
        self.frames = 0
        self.timeline_prefix_frames = 0
        self.presentation_finished = False
        self.shape = None
        self.closed = False
        self.base_env = base_env
        self.base_camera_frames = None
        self.capture_base_camera = None
        self.base_camera_last_step = None
        self.base_camera_last_frame = None
        # GIF is generated from a streamed intermediate, never an in-memory frame list.
        if video_format.lower() == 'gif':
            video_format, codec = 'mkv', 'ffv1'
        self.path = artifacts.resolve_output_video_path(
            Path(output_dir) / f'orbit_video.{video_format}', video_codec=codec,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = artifacts.open_video_writer(self.path, fps, codec, output_params)
        print(f'[ViewerOrbit] Recording: {self.path}; fps={fps}, clock=simulation')

    def attach_base_camera_buffer(self, frames, capture_frame):
        if self.closed or self.frames or frames or self.base_camera_frames is not None:
            raise RuntimeError('Attach an empty base-camera buffer once, before orbit recording starts')
        if not callable(capture_frame):
            raise TypeError('Base-camera capture must be callable')
        self.base_camera_frames = frames
        self.capture_base_camera = capture_frame
        print('[ViewerOrbit] Base-camera video synchronized to orbit FPS and duration; NPZ timing unchanged.')

    def capture(self, base_env, viewer):
        if self.closed or self.presentation_finished:
            return
        step = int(base_env.elapsed_steps.item())
        if step < self.start_step or (self.last_step is not None and step < self.last_step):
            raise ValueError('Orbit recording cannot span an environment reset; finish and start a new recording')
        if step == self.last_step:
            return
        # Repeat/drop frames to keep video duration independent of render speed and pauses.
        required_frames = self.timeline_prefix_frames + math.floor((step - self.start_step) * self.timestep * self.fps + 1e-8) + 1
        if required_frames > self.frames:
            self.append_viewer_frame(viewer, copies=required_frames - self.frames)
        self.last_step = step

    def append_viewer_frame(self, viewer, copies=1):
        rgba = np.asarray(viewer.window.get_picture('Color'))
        if rgba.ndim != 3 or rgba.shape[2] < 3 or not np.isfinite(rgba).all():
            raise ValueError('Orbit viewer must produce finite HxWxRGB(A) frames')
        rgb = (np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8)
        if self.shape is not None and rgb.shape != self.shape:
            raise ValueError('Viewer resolution changed during orbit recording; keep the window size fixed')
        self.shape = rgb.shape
        if self.base_camera_frames is not None:
            if len(self.base_camera_frames) != self.frames:
                raise RuntimeError('Synchronized base-camera buffer was modified outside orbit recording')
            step = int(self.base_env.elapsed_steps.item())
            if step != self.base_camera_last_step:
                self.base_camera_last_frame = self.capture_base_camera()
                self.base_camera_last_step = step
            # The final turn renders without physics steps. Reuse the same frame
            # object for that tail, avoiding repeated sensor captures or RGB copies.
        for _ in range(copies):
            self.writer.append_data(rgb)
            if self.base_camera_frames is not None:
                self.base_camera_frames.append(self.base_camera_last_frame)
            self.frames += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.writer.close()
        if self.frames:
            from openreal2sim.simulation.maniskill.scripts.rc5_unified_proxy_artifacts import write_debug_video_gif_from_video

            print(f'[ViewerOrbit] Saved {self.frames} frames: {self.path}')
            write_debug_video_gif_from_video(self.path, self.path.with_suffix('.gif'))


def start_orbit_video(env, output_dir, **settings):
    if getattr(env.unwrapped, '_debug_planner_viewer_orbit', None) is None:
        return
    if getattr(env.unwrapped, '_debug_planner_orbit_video', None) is not None:
        raise RuntimeError('Orbit recording already installed')
    env.unwrapped._debug_planner_orbit_video = OrbitVideoRecorder(env.unwrapped, output_dir, **settings)


def capture_orbit_video(env, viewer):
    recorder = getattr(env.unwrapped, '_debug_planner_orbit_video', None)
    if recorder is not None:
        recorder.capture(env.unwrapped, viewer)


def render_orbit_video_frame(env, viewer, projection=None):
    from .presentation_grid import sync_presentation_grid
    from .viewer_panorama import validate_viewer_panorama_camera
    validate_viewer_panorama_camera(env)
    sync_presentation_grid(env)
    env.render_human()
    # Shader/viewport initialization may rebuild the window camera using only FOV.
    # Reapply calibrated intrinsics before the final render that is recorded.
    if projection is not None:
        projection.apply(viewer)
    viewer.notify_render_update()
    viewer.render()
    validate_viewer_panorama_camera(env)


def finish_orbit_video(env):
    recorder = getattr(env.unwrapped, '_debug_planner_orbit_video', None)
    if recorder is not None:
        recorder.close()


def _record_camera_transition(env, viewer, start, end, duration, *, include_start):
    recorder = env.unwrapped._debug_planner_orbit_video
    orbit = env.unwrapped._debug_planner_viewer_orbit
    step = int(env.unwrapped.elapsed_steps.item())
    intervals = math.ceil(duration * recorder.fps)
    start_projection = orbit.home_projection if include_start else CameraProjection.from_viewer(viewer)
    end_projection = orbit.orbit_projection if include_start else orbit.home_projection
    for frame in range(0 if include_start else 1, intervals + 1):
        if viewer is None or viewer.closed:
            raise RuntimeError('Viewer closed during base_camera transition')
        if int(env.unwrapped.elapsed_steps.item()) != step:
            raise RuntimeError('Physics advanced during base_camera transition')
        pose = interpolate_camera_pose(start, end, frame / intervals)
        projection = interpolate_camera_projection(start_projection, end_projection, frame / intervals)
        projection.apply(viewer)
        viewer.set_camera_pose(pose)
        orbit.last_applied_pose = pose
        render_orbit_video_frame(env, viewer, projection)
        if int(env.unwrapped.elapsed_steps.item()) != step:
            raise RuntimeError('Physics advanced during base_camera transition')
        recorder.append_viewer_frame(viewer)
    return intervals


def begin_orbit_video_intro(env, viewer):
    """Record home-to-orbit motion before any episode actions, without physics."""
    orbit = getattr(env.unwrapped, '_debug_planner_viewer_orbit', None)
    if orbit is None or getattr(orbit.config, 'base_camera_transition', None) is None:
        return
    if orbit.transition_phase != 'pending':
        return
    recorder = getattr(env.unwrapped, '_debug_planner_orbit_video', None)
    if recorder is None or recorder.closed or recorder.frames:
        raise RuntimeError('base_camera intro requires a fresh orbit video recorder')
    step = int(env.unwrapped.elapsed_steps.item())
    if step != orbit.start_step or step != recorder.start_step:
        raise RuntimeError('Physics advanced before base_camera intro')
    print('[ViewerOrbit] base_camera intro: robot/physics frozen; episode clock starts at orbit entry.')
    recorder.timeline_prefix_frames = _record_camera_transition(
        env, viewer, orbit.base_camera_pose, orbit.config.pose_at(0),
        orbit.config.base_camera_transition.intro_duration_s, include_start=True)
    orbit.manual_offset = sapien.Pose()
    orbit.transition_phase = 'running'
    orbit.start_step = orbit.last_step = recorder.start_step = recorder.last_step = step


def complete_orbit_video_turn(env, viewer):
    """Finish the first camera route/revolution with physics frozen."""
    recorder = getattr(env.unwrapped, '_debug_planner_orbit_video', None)
    if recorder is None or recorder.closed:
        return
    orbit = env.unwrapped._debug_planner_viewer_orbit
    transition = getattr(orbit.config, 'base_camera_transition', None)
    if transition is not None:
        if orbit.transition_phase == 'returned':
            return
        if orbit.transition_phase != 'running':
            raise RuntimeError('base_camera intro must finish before completing orbit')
    duration = orbit.config.first_pass_duration_s
    if duration is None:
        print('[ViewerOrbit] Static camera (speed=0); no full-turn extension.')
        return
    if transition is not None:
        elapsed = (int(env.unwrapped.elapsed_steps.item()) - orbit.start_step) * orbit.timestep
        duration *= max(1, math.ceil(elapsed / duration - 1e-9))
    last_frame = recorder.timeline_prefix_frames + math.ceil(duration * recorder.fps)
    if recorder.frames > last_frame and transition is None:
        return
    label = 'waypoint route' if isinstance(orbit.config, WaypointCameraConfig) else '360-degree turn'
    print(f'[ViewerOrbit] Completing first {label}; robot/physics frozen.')
    while recorder.frames <= last_frame:
        seconds = min((recorder.frames - recorder.timeline_prefix_frames) / recorder.fps, duration)
        orbit.set_time(viewer, seconds)
        render_orbit_video_frame(env, viewer)
        recorder.append_viewer_frame(viewer)
    # Keep inspection at the final recorded pose rather than rewinding to the last env step.
    orbit.final_seconds = duration
    if transition is not None:
        print('[ViewerOrbit] base_camera outro: returning to the original sensor pose; robot/physics frozen.')
        _record_camera_transition(env, viewer, viewer.window.get_camera_pose(), orbit.base_camera_pose,
                                  transition.outro_duration_s, include_start=False)
        orbit.transition_phase = 'returned'
        recorder.presentation_finished = True
