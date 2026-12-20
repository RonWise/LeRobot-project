"""Bounded independent LeRobot writers, ordered merge and durable part recovery.

Each process owns a separate official dataset. No concurrent writes to shared
LeRobot metadata. The parent publishes only after the merged dataset validates.
"""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from .jobs import JobControl, atomic_json
from .artifacts import diagnostics_path, read_diagnostics_path, load_contract
from .video_acceleration import video_mode
from .video_queue import session_capacity


def worker_count(requested, episodes):
    requested = int(os.environ.get('SO101_EXPORT_WORKERS', '4')) if requested is None else requested
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1 or episodes < 1:
        raise ValueError('Export workers and episode count must be positive integers')
    budget = max(1, session_capacity() // 2) if video_mode() != 'cpu' else requested
    return min(requested, episodes, budget)


def partition_episodes(episodes, workers):
    """Contiguous parts retain the exact caller order after concatenation."""
    quotient, remainder = divmod(len(episodes), workers)
    parts = []; start = 0
    for i in range(workers):
        end = start + quotient + (i < remainder)
        parts.append(episodes[start:end]); start = end
    return parts


def part_command(job, version):
    return [sys.executable, '-m', 'openreal2sim.learning.so101.dataset_io.worker',
            '--job', str(job), '--format', version]


def run_parts(jobs, version, report, *, check, cancel_grace=5):
    """Children inherit the top-level job process group, including FFmpeg.

    The outer supervisor can kill the entire tree if the parent is stuck.
    Normal error/cancellation also cleans descendants for direct API callers.
    """
    running = {}; logs = []; signatures = None; results = [None] * len(jobs)
    try:
        for i, job in enumerate(jobs):
            check()
            log = (job/'worker.log').open('ab', buffering=0); logs.append(log)
            running[i] = subprocess.Popen(part_command(job, version), stdout=log, stderr=subprocess.STDOUT)
        while running:
            check(); state = []; changed = []
            for i, proc in list(running.items()):
                job = jobs[i]; result = JobControl(job).result()
                progress = job/'progress.json'
                value = json.loads(progress.read_text()) if progress.exists() else {'phase':'starting'}
                state.append(dict(part=i, **value)); changed.append(value)
                if result is not None:
                    if not result.get('ok'):
                        raise RuntimeError(f"Export part {i} failed: {result.get('error')}; {job}/worker.log")
                    # Wait for native cleanup, not only the atomic result file.
                    if proc.poll() is not None:
                        results[i] = result['value']; del running[i]
                elif proc.poll() is not None:
                    raise RuntimeError(f'Export part {i} exited {proc.returncode} without result: {job}')
            signature = json.dumps([len(running), changed], sort_keys=True)
            if signature != signatures:
                report('parallel_export', active_parts=len(running), completed_parts=len(jobs)-len(running),
                       total_parts=len(jobs), parts=state)
                signatures = signature
            if running:time.sleep(.1)
        return results
    finally:
        for i in running:JobControl(jobs[i]).cancel()
        if running:
            import psutil
            descendants = []
            for proc in running.values():
                try:descendants.extend(psutil.Process(proc.pid).children(recursive=True))
                except psutil.NoSuchProcess:pass
            deadline = time.monotonic()+cancel_grace
            while any(p.poll() is None for p in running.values()) and time.monotonic()<deadline:
                time.sleep(.05)
            for proc in running.values():
                if proc.poll() is None:
                    try:descendants.extend(psutil.Process(proc.pid).children(recursive=True))
                    except psutil.NoSuchProcess:pass
                    proc.kill()
                proc.wait()
            for child in descendants:
                try:child.kill()
                except psutil.NoSuchProcess:pass
            psutil.wait_procs(descendants, timeout=2)
        for log in logs:log.close()


def source_identity(episodes, version, workers):
    sources = []
    for value in episodes:
        path = Path(value).resolve()
        metadata = json.loads((path/'metadata.json').read_text())
        files = ['metadata.json', 'trajectory.npz']
        files += list(metadata.get('camera_storage', {}).get('videos', {}).values())
        stamps = []
        for name in sorted(set(files)):
            p = path/name; stat = p.stat()
            stamp = dict(path=str(p), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            if name in ('metadata.json', 'trajectory.npz'):
                stamp['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
            stamps.append(stamp)
        sources.append(stamps)
    code = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), Path(__file__).with_name('worker.py'), Path(__file__).with_name('streaming.py'),
             Path(__file__).with_name('artifacts.py'), Path(__file__).with_name('jobs.py'),
             Path(__file__).with_name('video_quality.py'), Path(__file__).with_name('video_validation.py')]}
    value = dict(sources=sources, version=version, workers=workers, code=code, encoder=video_mode())
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest(), value


def merge_v21(roots, stage, repo_id, check):
    """Use official v2.1 metadata/statistics API and retain encoded MP4 bytes."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.datasets.compute_stats import compute_episode_stats
    metas = [LeRobotDatasetMetadata(repo_id, root=r) for r in roots]
    first = metas[0]
    dst = LeRobotDatasetMetadata.create(repo_id, first.fps, copy.deepcopy(first.features),
                                        robot_type=first.robot_type, root=stage, use_videos=True)
    for src in metas:
        if (src.fps, src.robot_type, src.features) != (first.fps, first.robot_type, first.features):
            raise ValueError('Incompatible part features')
        for _, task in sorted(src.tasks.items()):
            if task not in dst.task_to_task_index:dst.add_task(task)
        for old_index in range(src.total_episodes):
            check(); ep = src.episodes[old_index]; index = dst.total_episodes
            table = pq.read_table(src.root/src.get_data_file_path(old_index)); n = len(table)
            remapped = {
                'index': np.arange(dst.total_frames, dst.total_frames+n),
                'episode_index': np.full(n, index, dtype=np.int64),
                'task_index': np.array([dst.task_to_task_index[src.tasks[int(t)]] for t in table['task_index'].to_pylist()])}
            for key, values in remapped.items():
                col=table.schema.get_field_index(key)
                table=table.set_column(col,table.schema.field(col),pa.array(values,type=table.schema.field(col).type))
            target=stage/dst.get_data_file_path(index);target.parent.mkdir(parents=True,exist_ok=True)
            pq.write_table(table,target)
            for camera in src.video_keys:
                target=stage/dst.get_video_file_path(index,camera);target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src.root/src.get_video_file_path(old_index,camera),target)
            stats=copy.deepcopy(src.episodes_stats[old_index])
            stats.update(compute_episode_stats(remapped,{k:dst.features[k] for k in remapped}))
            dst.save_episode(index,n,ep['tasks'],stats)


def refresh_v3_index_stats(stage, check):
    """Official aggregation remaps indices but leaves their old shard statistics."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import compute_episode_stats
    from lerobot.datasets.utils import load_stats, write_stats
    info=json.loads((stage/'meta/info.json').read_text())
    keys=['index','episode_index','task_index'];features={k:info['features'][k] for k in keys}
    tables=[pq.read_table(p,columns=keys) for p in sorted((stage/'data').rglob('*.parquet'))]
    table=pa.concat_tables(tables);arrays={k:table[k].to_numpy() for k in keys}
    stats=load_stats(stage);stats.update(compute_episode_stats(arrays,features));write_stats(stats,stage)
    for path in sorted((stage/'meta/episodes').rglob('*.parquet')):
        check();table=pq.read_table(path);rows=table.to_pylist()
        for row in rows:
            mask=arrays['episode_index']==row['episode_index']
            values=compute_episode_stats({k:v[mask] for k,v in arrays.items()},features)
            for key, fields in values.items():
                for name, value in fields.items():row[f'stats/{key}/{name}']=np.asarray(value).tolist()
        pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),path)


def write_parallel(output, repo_id, episodes, *, version, workers, progress=None, control=None):
    from .worker import validate_and_publish
    output=Path(output).resolve();episodes=[str(Path(p).resolve()) for p in episodes]
    if output.exists():raise FileExistsError(output)
    if diagnostics_path(output).exists():raise FileExistsError(diagnostics_path(output))
    output.parent.mkdir(parents=True,exist_ok=True)
    check=control.check if control else lambda:None
    def report(phase, **details):
        check();print(f'[LeRobot export] {phase}: {details}',flush=True)
        if progress:progress(phase,**details)
    identity, provenance=source_identity(episodes,version,workers)
    work=output.with_name(output.name+'.export-parts-'+identity[:16]);work.mkdir(exist_ok=True)
    with (work/'writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(work/'sources.json',provenance)
        parts=partition_episodes(episodes,workers);roots=[];jobs=[];reused=0
        for i,part in enumerate(parts):
            check();root=work/f'part_{i:03d}';roots.append(root)
            if root.exists():
                contract=load_contract(root)
                if contract['format']!=version or [r['raw_source'] for r in contract['episodes']]!=part:
                    raise ValueError(f'Invalid recovered part: {root}')
                reused+=1;continue
            job=work/f'job_{i:03d}_{uuid.uuid4().hex}';job.mkdir()
            atomic_json(job/'request.json',dict(operation='write',output=str(root),repo_id=repo_id,
                                               episodes=part,export_workers=1))
            jobs.append(job)
        report('parallel_start',workers=workers,episodes=len(episodes),reused_parts=reused,work_dir=str(work))
        run_parts(jobs,version,report,check=check)
        check()
        if source_identity(episodes,version,workers)[0]!=identity:
            raise ValueError('Raw sources changed during export; refusing to publish')
        stage=output.with_name(output.name+'.incomplete-'+uuid.uuid4().hex)
        report('merge',parts=len(roots),episodes=len(episodes))
        if version=='v3.0':
            from lerobot.datasets.aggregate import aggregate_datasets
            aggregate_datasets([repo_id]*len(roots),repo_id,roots=roots,aggr_root=stage)
            refresh_v3_index_stats(stage,check)
        else:merge_v21(roots,stage,repo_id,check)
        manifest=[];codecs=set()
        for root in roots:
            contract=load_contract(root);codecs.add(contract['video_codec'])
            if version == 'v3.0':
                from .video_quality import PROFILE
                if contract.get('video_quality') != PROFILE:
                    raise ValueError('Part video quality differs from the qualified profile')
            for row in contract['episodes']:
                check();old=row['episode_index'];row=dict(row,episode_index=len(manifest));manifest.append(row)
                shutil.copytree(read_diagnostics_path(root)/f'episode_{old:06d}',diagnostics_path(stage)/f"episode_{row['episode_index']:06d}")
        if len(codecs)!=1:raise ValueError('Part video codecs differ')
        extra=dict(export_workers=workers,reused_parts=reused,parallel_work_dir=str(work))
        return validate_and_publish(stage,output,repo_id,manifest,version,codecs.pop(),report,check,
                                    control=control,progress=progress,extra=extra)
