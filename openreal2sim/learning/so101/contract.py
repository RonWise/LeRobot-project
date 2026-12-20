"""Stage 2 raw -> LeRobot frame contract. No privileged policy inputs."""
import numpy as np

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
CAMERAS = {'observation.images.front': 'base_camera', 'observation.images.wrist': 'wrist_camera'}
FPS = 20
STATUS = 'SIM_ONLY_PROVISIONAL'


def validate_raw(raw, metadata, require_success=True):
    if require_success and not metadata['outcome']['success']:
        raise ValueError('Only successful episodes belong in this dataset')
    if metadata.get('collection_kind') == 'dagger_expert':
        from .dagger.contract import validate_continuation
        validate_continuation(raw, metadata)
    count = len(raw['commanded_action'])
    if count == 0:
        raise ValueError('Empty episode')
    for key in ['measured_state', 'commanded_action', 'applied_action', 'next_measured_state']:
        value = raw[key]
        if value.shape != (count, 6) or value.dtype != np.float32:
            raise ValueError(f'{key}: expected float32 [T,6]')
        if not np.isfinite(value).all():
            raise ValueError(f'{key}: all values must be finite')
    for camera in CAMERAS.values():
        shape = tuple(metadata.get('camera_shapes', {}).get(camera, (256, 256, 3)))
        if len(shape) != 3 or shape[-1] != 3 or min(shape) <= 0:
            raise ValueError(f'{camera}: invalid RGB shape')
        if raw[camera].shape != (count + 1, *shape) or raw[camera].dtype != np.uint8:
            raise ValueError(f'{camera}: expected T+1 uint8 RGB observations')
    timestamps = raw['timestamp_s']
    if timestamps.shape != (count + 1,) or not np.isfinite(timestamps).all():
        raise ValueError('Expected finite T+1 timestamps')
    if not np.allclose(timestamps, np.arange(count + 1) / FPS, atol=1e-9, rtol=0):
        raise ValueError('Raw timestamps must match the actual 20 Hz control clock')
    return count


def make_frame(raw, metadata, index):
    if not 0 <= index < len(raw['commanded_action']):
        raise IndexError('Terminal observation has no action')
    return {**{feature: raw[camera][index] for feature, camera in CAMERAS.items()},
            'observation.state': raw['measured_state'][index].copy(),
            'action': raw['commanded_action'][index].copy(),
            'task': metadata['task_instruction']}
