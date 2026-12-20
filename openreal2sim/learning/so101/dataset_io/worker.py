"""Pinned official LeRobot API worker. Numeric reader supports both on-disk layouts."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import signal
import sys
import threading
import time
import traceback
import uuid

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import LIBRARY_VERSIONS, READ_VERSIONS
from .client import ROOT, atomic_json
from .jobs import JobControl, JobCancelled, publish_directories
from .artifacts import diagnostics_path, read_diagnostics_path, load_contract, CONTRACT
from .streaming import load_raw_episode, _Encoder
from .video_acceleration import select_h264_encoder, video_mode
from .video_queue import nvenc_sessions
from .video_quality import PROFILE, native_quality, configure_encoder
from ..contract import JOINTS, CAMERAS, FPS, validate_raw, make_frame
from ..embodiment import JointMapping


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_episode(root, episode, units='auto', calibration=None, *, output, profile=None):
    """Use episode metadata, never assume a v3 shard is one episode.

    This is numeric trajectory import, not a dataset format converter. The source
    videos and their episode offsets are retained as references in provenance.
    """
    root = Path(root).resolve()
    info = json.loads((root / 'meta/info.json').read_text())
    version = info['codebase_version']
    require(version in READ_VERSIONS, f'Unsupported source format {version}')
    for key in ('observation.state', 'action'):
        f = info['features'][key]
        require(f['shape'] == [6] and [n.removesuffix('.pos') for n in f['names']] == JOINTS,
                f'Expected SO101 six-joint order for {key}')
    if version == 'v2.1':
        rows = jsonl(root / 'meta/episodes.jsonl')
    else:
        rows = [r for p in sorted((root / 'meta/episodes').rglob('*.parquet')) for r in pq.read_table(p).to_pylist()]
    selected = [r for r in rows if r['episode_index'] == episode]
    require(len(selected) == 1, 'Episode missing or duplicated in metadata')
    ep = selected[0]
    fmt = dict(episode_index=episode, episode_chunk=episode // info['chunks_size'])
    if version == 'v3.0':
        fmt.update(chunk_index=ep['data/chunk_index'], file_index=ep['data/file_index'])
    path = root / info['data_path'].format(**fmt)
    table = pq.read_table(path)
    table = table.filter(pc.equal(table['episode_index'], episode))
    count = ep['length']
    require(len(table) == count and count >= 1, 'Episode length mismatch or empty episode')
    require(np.array_equal(table['frame_index'].to_numpy(), np.arange(count)), 'Noncontiguous frame order')
    if version == 'v3.0':
        require(np.array_equal(table['index'].to_numpy(), np.arange(ep['dataset_from_index'], ep['dataset_to_index'])),
                'v3 global episode bounds mismatch')
    ts = table['timestamp'].to_numpy().astype('float64')
    fps = info['fps']
    require(fps == FPS, 'SO101 controller is 20 Hz; explicit resampling is required for another FPS')
    require(np.allclose(ts, np.arange(count) / fps, rtol=0, atol=1e-4), 'Irregular episode timestamps')
    states = np.asarray(table['observation.state'].to_pylist(), dtype='float64')
    actions = np.asarray(table['action'].to_pylist(), dtype='float64')
    require(np.isfinite(states).all() and np.isfinite(actions).all(), 'Nonfinite joint values')
    contract = load_contract(root)
    if units == 'auto':
        if contract.get('units') == 'absolute_urdf_radians' or info.get('robot_type') == 'so101_sim_provisional':
            units = 'radians'
        else:
            raise ValueError('Units not declared by this dataset. Select --lerobot_units radians or hardware_degrees_percent and calibration explicitly.')
    q, commands = states.copy(), actions.copy()
    calibration_hash = None
    if units == 'hardware_degrees_percent':
        require(calibration is not None or profile is not None, 'Hardware degrees/percent requires follower calibration JSON or frozen profile')
        if profile is not None:
            mapping = JointMapping.load(profile)
            if calibration is not None:
                cal = json.loads(Path(calibration).read_text())
                require(cal == mapping.profile['follower_calibration'], 'Calibration disagrees with frozen profile')
        else:
            mapping = JointMapping.from_calibration(json.loads(Path(calibration).read_text()))
        calibration_hash = sha(calibration) if calibration is not None else None
        q, commands = mapping.to_urdf(states), mapping.to_urdf(actions)
        ticks = mapping.encoder_ticks(states)
        require(np.max(np.abs(ticks - np.rint(ticks))) < .002, 'Hardware states do not match calibrated tick lattice')
    require(units in ('radians', 'hardware_degrees_percent'), 'Unsupported units')
    cameras = {}
    for key, feature in info['features'].items():
        if feature['dtype'] != 'video':
            continue
        video_fmt = dict(fmt, video_key=key)
        offset = 0.
        if version == 'v3.0':
            video_fmt.update(chunk_index=ep[f'videos/{key}/chunk_index'], file_index=ep[f'videos/{key}/file_index'])
            offset = ep[f'videos/{key}/from_timestamp']
            require(np.isclose(ep[f'videos/{key}/to_timestamp'] - offset, count / fps, atol=1e-4), 'Video episode bounds mismatch')
        video = root / info['video_path'].format(**video_fmt)
        require(video.exists(), f'Missing source camera video: {video}')
        cameras[key] = dict(path=str(video), from_timestamp=offset, frames=count, shape=feature['shape'])
    side = read_diagnostics_path(root) / f'episode_{episode:06d}'
    terminal_path = side / 'terminal.npz'
    terminal_used = False
    if terminal_path.exists() and contract.get('terminal_has_action') is False and units == 'radians':
        with np.load(terminal_path, allow_pickle=False) as terminal:
            last = terminal['measured_state']
            require(last.shape == (6,) and np.isfinite(last).all(), 'Invalid terminal state')
            require(np.isclose(terminal['timestamp_s'], count / fps), 'Terminal time mismatch')
        q = np.concatenate([q, last[None]])
        times = np.arange(count + 1) / fps
        terminal_used = True
    else:
        # External recordings have N rows, not N+1. Keep final raw action as provenance.
        require(count >= 2, 'One observation without a terminal sidecar has no replay interval')
        commands = commands[:-1]
        times = ts - ts[0]
    output = Path(output)
    bundle = {}
    for field, name in [('embedded_runtime_config_yaml', 'runtime_config.yaml'),
                        ('embedded_runtime_request_json', 'runtime_request.json')]:
        if (side / name).is_file():
            bundle[field] = (side / name).read_text()
    require(not bundle or len(bundle) == 2, 'Incomplete episode runtime bundle')
    episode_meta=json.loads((side/'metadata.json').read_text()) if (side/'metadata.json').is_file() else {}
    response=episode_meta.get('provenance',{}).get('response',{})
    if episode_meta.get('collection_kind')=='planner' and response.get('gripper_response')=='lelab':
        from openreal2sim.simulation.so101_response import planner_timing_fields
        require(terminal_used and episode_meta['action_count']==count, 'Incomplete planner episode')
        bundle.update(planner_timing_fields(count,episode_meta['outcome']['substeps'],response))
    if contract.get('collection_kind')=='dagger_expert' or episode_meta.get('collection_kind')=='dagger_expert':
        bundle['requires_continuation_state']=True
    elif contract.get('provenance'):
        provenance=read_diagnostics_path(root)/contract['provenance']
        require(sha(provenance)==contract['provenance_sha256'],'Provenance changed')
        row=next(r for r in json.loads(provenance.read_text())['episodes'] if r['episode_index']==episode)
        if row.get('collection_kind')=='dagger_expert':bundle['requires_continuation_state']=True
    np.savez_compressed(output, state_rad=q, action_rad=commands, timestamp_s=times,
                        raw_state=states, raw_action=actions, **bundle)
    result = dict(path=str(output), root=str(root), episode=episode, format=version,
                  fps=fps, task='; '.join(ep['tasks']), units=units, cameras=cameras,
                  replay_intervals=len(commands), source_rows=count, terminal_sidecar_used=terminal_used,
                  calibration_sha256=calibration_hash, data_sha256=sha(path),
                  coordinate_profile_id=mapping.profile_id if units == "hardware_degrees_percent" else None,
                  final_action_omitted=not terminal_used, runtime_bundle_used=bool(bundle),
                  hardware_mapping='PROVISIONAL; existing follower tick mapping; no second homing offset')
    atomic_json(output.with_suffix('.json'), result)
    return result


def wait_video_capacity(dataset, check=lambda: None):
    """Pinned LeRobot 0.4.4 drops on a 100 ms queue timeout; block before feeding.

    This export has one producer. Consumers can only free queue space, so once
    every camera has capacity, the native feed_frame cannot encounter a full
    queue. A dead/stuck encoder is an error, never a silently missing frame.
    """
    encoder = dataset._streaming_encoder
    if encoder is None:
        return
    deadline = time.monotonic() + 60
    for key, pending in encoder._frame_queues.items():
        while pending.full():
            check()
            if not encoder._threads[key].is_alive():
                raise RuntimeError(f'Native video encoder stopped: {key}')
            if time.monotonic() > deadline:
                raise TimeoutError(f'Native video encoder stalled: {key}')
            time.sleep(.005)


def prepare_dataset_access(root):
    """Publish Docker artifacts for the owner of the bind-mounted workspace.

    Native v3 video concatenation can retain mkstemp's mode 0600. A root
    worker can validate that MP4 while the desktop user cannot read it.
    Transfer ownership without making private files world-readable.
    """
    root = Path(root)
    paths = [root, *root.rglob('*')]
    require(not any(p.is_symlink() for p in paths), 'Generated dataset must not contain symlinks')
    owner = ROOT.stat() if os.geteuid() == 0 else root.stat()
    for path in paths:
        mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(mode | 0o600 | (0o100 if path.is_dir() else 0))
        if os.geteuid() == 0:
            os.chown(path, owner.st_uid, owner.st_gid, follow_symlinks=False)
    return dict(uid=owner.st_uid, gid=owner.st_gid, entries=len(paths))


def write_dataset(output, repo_id, episodes, *, version, progress=None, control=None, export_workers=None):
    from .parallel_export import worker_count, write_parallel
    count = worker_count(export_workers, len(episodes))
    if count > 1:
        return write_parallel(output, repo_id, episodes, version=version, workers=count,
                              progress=progress, control=control)
    return _write_dataset(output, repo_id, episodes, version=version, progress=progress, control=control)


def _write_dataset(output, repo_id, episodes, *, version, progress=None, control=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    check = control.check if control is not None else lambda: None
    def report(phase, **details):
        check()
        print(f'[LeRobot export] {phase}: {details}', flush=True)
        if progress is not None:
            progress(phase, **details)
    report('start', episodes=len(episodes), format=version)
    output = Path(output).resolve()
    require(not output.exists(), f'Destination exists: {output}')
    require(not diagnostics_path(output).exists(), f'Diagnostics destination exists: {diagnostics_path(output)}')
    require(episodes, 'No episodes to write')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(output.name + '.incomplete-' + uuid.uuid4().hex)
    dataset = None
    manifest = []
    features = None
    physical = None
    legacy_encoders = {}
    video_codec = None
    report('waiting_for_nvenc', sessions=len(CAMERAS))
    # Release both leases after encoder cleanup, BEFORE CPU validation.
    with (nvenc_sessions(count=len(CAMERAS), cancel=control) if video_mode() != 'cpu' else nullcontext()), \
         (native_quality() if version == 'v3.0' else nullcontext()):
        try:
            for index, source in enumerate(episodes):
                source = Path(source)
                metadata = json.loads((source / 'metadata.json').read_text())
                measured = metadata.get('collection_kind') == 'paired_robot'
                if physical is not None and physical != measured:
                    raise ValueError('Export measured and simulated pairs to separate roots')
                physical = measured
                report('raw_load', episode=index+1, episodes=len(episodes), source=str(source))
                with load_raw_episode(source) as raw:
                    # Planner data retains the independent evaluator gate; UI recordings are explicitly unqualified.
                    qualified = metadata.get('collection_kind', 'planner') in ('planner', 'dagger_expert')
                    count = validate_raw(raw, metadata, require_success=qualified)
                    require(np.allclose(raw['measured_state'][1:], raw['next_measured_state'][:-1], atol=1e-6, rtol=0),
                            'Episode contains a reset/discontinuity between adjacent observations')
                    require(np.array_equal(raw['terminal_measured_state'], raw['next_measured_state'][-1]), 'Terminal state mismatch')
                    current_features = {key: {'dtype': 'video', 'shape': raw[camera].shape[1:],
                                              'names': ['height', 'width', 'channels']} for key, camera in CAMERAS.items()}
                    current_features.update({key: {'dtype': 'float32', 'shape': (6,), 'names': JOINTS}
                                             for key in ['observation.state', 'action']})
                    if dataset is None:
                        features = current_features
                        kwargs = dict(root=stage, fps=FPS, features=copy.deepcopy(features), robot_type='so101_follower' if physical else 'so101_sim_provisional',
                                      video_backend='pyav', image_writer_threads=4)
                        video_codec = select_h264_encoder([raw[cam].shape[1:] for cam in CAMERAS.values()],
                            backend='pyav' if version=='v3.0' else 'ffmpeg')
                        report('encoder', codec=video_codec, device='GPU' if video_codec=='h264_nvenc' else 'CPU')
                        if version == 'v3.0':
                            kwargs.update(vcodec=video_codec, encoder_threads=2, streaming_encoding=True,
                                          encoder_queue_maxsize=2, image_writer_threads=0)
                        dataset = LeRobotDataset.create(repo_id, **kwargs)
                        if version == 'v3.0':
                            configure_encoder(dataset)
                            report('video_quality', **PROFILE)
                    require(features == current_features, 'Camera resolution changed between episodes; use a separate dataset')
                    if version == 'v2.1':
                        # Official 0.3.3 skips encoding existing videos. Feed MP4s
                        # incrementally; let its API own Parquet, stats and metadata.
                        for key,cam in CAMERAS.items():
                            legacy_encoders[key] = _Encoder(stage/dataset.meta.get_video_file_path(index,key),
                                raw[cam].shape[1:],lossless=False,codec=video_codec)
                    sample_indices=sorted({0,count//2,count-1})
                    rgb_reference={cam:[] for cam in CAMERAS.values()}
                    for i in range(count):
                        check()
                        if i % 100 == 0:
                            report('frames', episode=index+1, episodes=len(episodes), frame=i, frames=count)
                        frame = make_frame(raw, metadata, i)
                        if i in sample_indices:
                            for key,cam in CAMERAS.items():rgb_reference[cam].append(frame[key].copy())
                        if version == "v2.1":
                            for key,encoder in legacy_encoders.items():
                                encoder.append(frame[key])
                            task = frame.pop("task")
                            dataset.add_frame(frame, task=task)
                        else:
                            wait_video_capacity(dataset, check)
                            dataset.add_frame(frame)
                            require(not any(dataset._streaming_encoder._dropped_frames.values()),
                                    'Native video encoder dropped a frame')
                        # v2.1 has no native streaming encoder. Bound its PNG writer
                        # to eight RGB pairs instead of an unbounded async backlog.
                        if version == 'v2.1' and (i+1) % 8 == 0:
                            dataset.image_writer.wait_until_done()
                    report('encode', episode=index+1, episodes=len(episodes), frames=count)
                    if version == 'v3.0':
                        dataset.save_episode(parallel_encoding=False)
                    else:
                        for encoder in legacy_encoders.values():
                            encoder.finish()
                            encoder.partial.replace(encoder.path)
                        legacy_encoders.clear()
                        dataset.save_episode()
                        # Existing-video fast path leaves PNGs used for statistics.
                        for key in CAMERAS:
                            images=dataset._get_image_file_path(episode_index=index,image_key=key,frame_index=0).parent
                            if images.exists():shutil.rmtree(images)
                    side = diagnostics_path(stage) / f'episode_{index:06d}'
                    side.mkdir(parents=True)
                    np.savez_compressed(side/'rgb_reference.npz',frame_index=np.asarray(sample_indices),
                        **{cam:np.stack(frames) for cam,frames in rgb_reference.items()})
                    np.savez_compressed(side / 'terminal.npz', measured_state=raw['terminal_measured_state'],
                        timestamp_s=raw['timestamp_s'][-1], **{cam: raw[cam][-1] for cam in CAMERAS.values()})
                    diagnostic_keys = ['applied_action', 'clipping_flag', 'next_measured_state', 'terminated',
                                       'truncated', 'wall_timestamp_s', 'ui_action', 'camera_receive_s', 'read_s', 'send_s']
                    np.savez_compressed(side / 'action_diagnostics.npz', **{k:raw[k] for k in diagnostic_keys if k in raw})
                    for field, name in [('embedded_runtime_config_yaml', 'runtime_config.yaml'),
                                        ('embedded_runtime_request_json', 'runtime_request.json')]:
                        if field in raw:
                            (side / name).write_text(str(raw[field].item()))
                    shutil.copyfile(source / 'metadata.json', side / 'metadata.json')
                    if (source / 'diagnostics.json').exists():
                        shutil.copyfile(source / 'diagnostics.json', side / 'diagnostics.json')
                    manifest.append(dict(episode_index=index, frames=count, raw_source=str(source),
                                         sha256=sha(source / 'trajectory.npz'), qualified=qualified))
                    report('episode_saved', episode=index+1, episodes=len(episodes), frames=count)
            report('finalize', episodes=len(episodes))
            if version == 'v3.0':
                dataset.finalize()
        finally:
            for encoder in legacy_encoders.values():
                encoder.abort()
            if dataset is not None:
                # finalize also cancels a partially fed streaming encoder on errors.
                try:
                    if version == 'v3.0':
                        dataset.finalize()
                finally:
                    dataset.stop_image_writer()
    return validate_and_publish(stage, output, repo_id, manifest, version, video_codec,
                                report, check, control=control, progress=progress)


def validate_episode_columns(data, *, index, offset, count, task_index):
    expected = dict(index=np.arange(offset, offset+count), episode_index=np.full(count,index),
                    frame_index=np.arange(count), timestamp=np.arange(count)/FPS,
                    task_index=np.full(count,task_index))
    for key, value in expected.items():
        got = np.asarray(data[key])
        equal = (np.allclose(got,value,atol=1e-4,rtol=0) if key=='timestamp'
                 else np.array_equal(got,value))
        require(got.shape==value.shape and equal, f'Episode column mismatch: {key}')


def validate_episode_numbers(data, raw, *, index, offset, count, task_index):
    """Fetch one contiguous batch instead of formatting every column row by row."""
    chunk = data[offset:offset+count]
    validate_episode_columns(chunk, index=index, offset=offset, count=count, task_index=task_index)
    for key, original in [('observation.state', 'measured_state'), ('action', 'commanded_action')]:
        require(np.array_equal(chunk[key], raw[original]), f'Numeric roundtrip mismatch: {key}')


def validate_recordings(loaded, stage, manifest, report, check, *, workers):
    """Check merged episodes concurrently. Only the coordinator writes the manifest."""
    numbers = loaded.hf_dataset.with_format('numpy', columns=[
        'index', 'episode_index', 'frame_index', 'timestamp', 'task_index', 'observation.state', 'action'])

    def validate_one(row, offset):
        index, count = row['episode_index'], row['frames']
        side = diagnostics_path(stage) / f'episode_{index:06d}'
        task = json.loads((side / 'metadata.json').read_text())['task_instruction']
        task_index = loaded.meta.get_task_index(task)
        require(task_index is not None, 'Task missing from merged metadata')
        with load_raw_episode(row['raw_source'], include_rgb=False) as raw:
            validate_episode_numbers(numbers, raw, index=index, offset=offset, count=count, task_index=task_index)
        expected = sorted({0, count//2, count-1})
        with np.load(side / 'rgb_reference.npz') as reference:
            require(reference['frame_index'].tolist() == expected, 'RGB validation sample indices mismatch')
            # Each key in a compressed NPZ is inflated on every access.
            samples = {cam: reference[cam] for cam in CAMERAS.values()}
        errors = {key: [] for key in CAMERAS}
        for sample, i in enumerate(expected):
            check()
            frame = loaded[offset + i]
            require(int(frame['episode_index']) == index, 'Episode boundary mismatch')
            for key, cam in CAMERAS.items():
                rgb = frame[key].numpy()
                original_rgb = samples[cam][sample]
                require(rgb.shape == (3, *original_rgb.shape[:2]) and np.isfinite(rgb).all(),
                        f'Camera decode failed: {key}')
                error = float(np.mean(np.abs(rgb.transpose(1,2,0)*255 - original_rgb.astype(np.float32))))
                require(error < 12, f'RGB sample differs excessively from pre-action frame: {key}, {i}, MAE={error}')
                errors[key].append(error)
        return errors

    offset = 0
    video_counts = {}
    # Only one batch in flight. PyAV opens a private container per sample.
    with (ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        for start in range(0, len(manifest), workers):
            batch = manifest[start:start+workers]
            offsets = []
            for row in batch:
                report('validate', episode=row['episode_index']+1, episodes=len(manifest),
                       check='numeric_and_rgb', workers=workers)
                for key in CAMERAS:
                    video = stage / loaded.meta.get_video_file_path(row['episode_index'], key)
                    video_counts[video] = video_counts.get(video, 0) + row['frames']
                offsets.append(offset)
                offset += row['frames']
            results = (pool.map if pool else map)(validate_one, batch, offsets)
            for row, errors in zip(batch, results):
                row['rgb_sample_mae_uint8'] = errors
    return offset, video_counts


def validate_and_publish(stage, output, repo_id, manifest, version, video_codec, report, check,
                         *, control=None, progress=None, extra=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    # Full numeric check and sampled decode through the official reader, before publication.
    report('validate', check='official_loader', episodes=len(manifest))
    loaded = LeRobotDataset(repo_id, root=stage, video_backend='pyav', download_videos=False)
    require(loaded.meta.info['codebase_version'] == version, 'Writer produced wrong format')
    require(len(loaded) == sum(r['frames'] for r in manifest), 'Written frame count mismatch')
    from .video_validation import validate_videos, validation_workers
    # Part writers already run in separate processes. Reuse their budget only after the merge.
    parts = (extra or {}).get('export_workers', 1) if version == 'v3.0' else 1
    # Sample seeks using the official loader cost more CPU than sequential PTS decoding.
    workers = min(parts, validation_workers(default=2))
    offset, video_counts = validate_recordings(loaded, stage, manifest, report, check, workers=workers)
    video_validation_started=time.perf_counter()
    validate_videos(video_counts,fps=FPS,report=report,check=check)
    report('validation_timing',video_wall_s=time.perf_counter()-video_validation_started)
    contract = dict(format=version, library=LIBRARY_VERSIONS[version], video_codec=video_codec, units='absolute_urdf_radians',
        joint_order=JOINTS, cameras=CAMERAS, fps=FPS, label='commanded_joint_target',
        alignment='RGB/state[t] -> action[t]; terminal RGB/state[T] is sidecar only',
        terminal_has_action=False,
        status='REAL_PENDING_REVIEW' if loaded.meta.info.get('robot_type') == 'so101_follower' else 'SIM_ONLY_PROVISIONAL', episodes=manifest,
        validation='Official loader: all numeric rows exact, sampled RGB MAE < 12/255; PyAV: every video frame decoded, counts and 20 Hz PTS checked')
    if version == 'v3.0':
        for key in CAMERAS:
            require(loaded.meta.info['features'][key]['info']['video.pix_fmt'] == PROFILE['pix_fmt'],
                    'Published pixel format differs from the qualified profile')
        contract['video_quality'] = dict(PROFILE)
    atomic_json(diagnostics_path(stage) / CONTRACT, contract)
    report('permissions', **prepare_dataset_access(stage))
    report('permissions', artifact='diagnostics', **prepare_dataset_access(diagnostics_path(stage)))
    value = dict(output=str(output), diagnostics=str(diagnostics_path(output)), format=version, library=LIBRARY_VERSIONS[version], video_codec=video_codec,
                 episodes=len(manifest), frames=offset, cameras=list(CAMERAS), **(extra or {}))
    if control is not None:
        control.publish(stage, output, value, sidecar=(diagnostics_path(stage), diagnostics_path(output)))
    else:
        publish_directories(stage, output, sidecar=(diagnostics_path(stage), diagnostics_path(output)))
    # No cancellation check after the atomic commit.
    if progress is not None:
        progress('done', **value)
    return value


def execute_job(job, version):
    """One isolated job; publication writes the result under the cancellation lock."""
    job = Path(job)
    control = JobControl(job)
    try:
        control.check()
        data = json.loads((job/'request.json').read_text())
        operation = data.pop('operation')
        def progress(phase, **details):
            atomic_json(job/'progress.json', dict(phase=phase, updated_at=time.time(), **details))
        progress('started', pid=os.getpid())
        if operation == 'read':
            result = read_episode(**data, output=job/'input.npz')
            with control.locked():
                control.check()
                atomic_json(job/'result.json', dict(ok=True, value=result))
        elif operation == 'write':
            result = write_dataset(**data, version=version, progress=progress, control=control)
            control.finish(dict(ok=True, value=result))
        else:
            raise ValueError(f'Unsupported operation {operation}')
    except Exception as exc:
        (job/'error.txt').write_text(traceback.format_exc())
        cancelled = control.is_set() or isinstance(exc, JobCancelled)
        control.finish(dict(ok=False, status='cancelled' if cancelled else 'failed',
                            error=f'{type(exc).__name__}: {exc}'))
        traceback.print_exc()


def supervise_job(job, version, *, cancel_grace=5, command=None):
    """Keep the persistent worker alive; bound cancellation even in native code.

    Encoders/decoders inherit this job's private process group. Only that group
    is terminated if cooperative cleanup cannot finish within the grace period.
    """
    job = Path(job); control = JobControl(job)
    if control.result() is not None:
        return
    if control.is_set():
        control.finish(dict(ok=False, status='cancelled', error='Cancelled before start'))
        return
    command = command or [sys.executable, '-m', 'openreal2sim.learning.so101.dataset_io.worker', '--job', str(job), '--format', version]
    with (job/'worker.log').open('ab', buffering=0) as logfile:
        process = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True)
        cancelling = None
        try:
            while process.poll() is None:
                # A queued cancellation must not wait behind an unrelated export.
                for request in job.parent.glob('*/cancel.json'):
                    other = JobControl(request.parent)
                    if request.parent != job and other.result() is None:
                        other.finish(dict(ok=False, status='cancelled', error='Cancelled before start'))
                if control.is_set():
                    # Wait for the publication lock before deciding whether kill
                    # is safe. A committed dataset must keep its successful result.
                    result = control.cancel()
                    if result is None:
                        cancelling = cancelling or time.monotonic()
                        if time.monotonic()-cancelling >= cancel_grace:
                            os.killpg(process.pid, signal.SIGKILL)
                            break
                time.sleep(.05)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        # Clean up any surviving native grandchildren before acknowledging exit.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if control.result() is None:
            control.finish(dict(ok=False, status='cancelled' if control.is_set() else 'failed',
                                error=f'Job process exited {process.returncode}; see worker.log'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--queue', type=Path)
    p.add_argument('--job', type=Path)
    p.add_argument('--format', choices=READ_VERSIONS, default='v3.0')
    args = p.parse_args()
    import lerobot
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION
    require(lerobot.__version__ == LIBRARY_VERSIONS[args.format] and CODEBASE_VERSION == args.format,
            'Worker must use the pinned library and dataset format')
    if args.job is not None:
        execute_job(args.job, args.format)
        return
    if args.queue is None:
        p.error('--queue or --job is required')
    args.queue.mkdir(parents=True, exist_ok=True)
    lock = (args.queue / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def heartbeat():
        while True:
            atomic_json(args.queue / 'ready.json', dict(format=args.format, library=lerobot.__version__, pid=os.getpid()))
            time.sleep(2)
    threading.Thread(target=heartbeat, daemon=True).start()
    print(f'READY {args.format} / LeRobot {lerobot.__version__}', flush=True)
    while True:
        for request in sorted(args.queue.glob('*/request.json')):
            job = request.parent
            if (job / 'result.json').exists():
                continue
            supervise_job(job, args.format)
        time.sleep(.2)


if __name__ == '__main__':
    main()
