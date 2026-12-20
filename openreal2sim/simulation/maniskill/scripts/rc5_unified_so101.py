"""SO101 adapter for the existing unified runner and collection manifest layer.

This is not another CLI. Motion execution remains in the qualified bounded
SO101 backend; layout resolution/materialization is shared with RC5 collection.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import sys
import time
import threading
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

from openreal2sim.learning.so101.dataset_io.jobs import atomic_json, CancellationPending
from openreal2sim.simulation.so101_layouts import BASE, SCENE, check_profile, release_offset

from .rc5_unified_bootstrap import load_runner_config
from .rc5_unified_collection import (
    _resolve_episode_specs, _clone_runtime_config_with_episode_placement,
)


def uses_so101(args):
    if not args.key:
        return False
    config = load_runner_config(args.config_path)
    return config.get('local', {}).get(args.key, {}).get('simulation', {}).get('robot_uids') == 'so101_openr2s'


def _validate(args, argv, unknown):
    if unknown:
        raise ValueError('Unsupported SO101 arguments: ' + ' '.join(unknown))
    supported = {'config_path', 'key', 'scene', 'motion_backend', 'run_mode', 'output_dir',
                 'headless', 'num_envs', 'collection_manifest', 'placement_manifest',
                 'placement_seed_start', 'num_episodes', 'seed_position_jitter_xy',
                 'runtime_sim_patch', 'planning_timeout', 'planning_workers', 'dry_run', 'no_lerobot', 'so101_raw_rgb', 'so101_recovery_home',
                 'task_type', 'task_object_id', 'task_destination_id', 'task_prompt','gripper_response',
                 'lerobot_start_timeout', 'lerobot_idle_timeout', 'lerobot_total_timeout', 'lerobot_export_workers',
                 'lerobot_output', 'lerobot_format', 'lerobot_repo_id', 'lerobot_task', 'lerobot_queue'}
    flags = {v.split('=')[0].lstrip('-').replace('-', '_') for v in argv if v.startswith('--')}
    if flags - supported:
        raise ValueError('Unsupported SO101 options (not silently forwarded to RC5): ' + ', '.join(sorted(flags-supported)))
    if args.motion_backend not in (None, 'so101_mplib'):
        raise ValueError('SO101 requires --motion_backend so101_mplib (or omit for automatic selection)')
    if 'task_type' in flags and args.task_type not in ('pick_and_place','pick_up'):
        raise ValueError('SO101 supports pick_and_place and pick_up')
    args._so101_explicit_task = args.task_type if 'task_type' in flags else None
    if args.task_object_id not in (None, 'blue_cube') or args.task_destination_id not in (None, 'red_plate'):
        raise ValueError('SO101 task currently uses blue_cube and red_plate')
    if args.num_envs < 1 or not math.isfinite(args.planning_timeout) or args.planning_timeout <= 0:
        raise ValueError('num_envs and planning_timeout must be positive')
    if args.lerobot_export_workers < 1:
        raise ValueError('lerobot_export_workers must be positive')
    if args.planning_workers < 1:
        raise ValueError('planning_workers must be positive')
    if args.planning_timeout <= .5:
        raise ValueError('planning_timeout must exceed the 0.5s cleanup reserve')
    if args.collection_manifest and args.placement_manifest:
        raise ValueError('Use one of collection_manifest / placement_manifest (aliases)')
    if getattr(args, 'so101_recovery_home', None) is not None and not (
            args.no_lerobot and args.so101_raw_rgb and args.num_envs == 1):
        raise ValueError("Recovery requires one SO101 environment and --no_lerobot --so101_raw_rgb")
    if args.no_lerobot and args.lerobot_output:
        raise ValueError('no_lerobot conflicts with lerobot_output')
    if args.run_mode == 'episode' and (args.collection_manifest or args.placement_manifest or
            args.placement_seed_start is not None or args.num_episodes is not None):
        raise ValueError('Placement variants require --run_mode collection')
    if not math.isfinite(args.seed_position_jitter_xy):
        raise ValueError('seed_position_jitter_xy must be finite')


def _validate_layout(config, key):
    sim = config['local'][key]['simulation']
    if sim.get('robot_uids') != 'so101_openr2s' or sim.get('control_mode') != 'pd_joint_pos':
        raise ValueError('SO101 planner requires its absolute joint controller')
    objects = sim['object_placements']
    task = config['local'][key].get('task_type','pick_and_place')
    if task not in ('pick_and_place','pick_up'):
        raise ValueError('Unknown SO101 task type')
    allowed = [{'blue_cube','red_plate'}] if task=='pick_and_place' else [{'blue_cube','red_plate'},{'blue_cube'}]
    if set(objects) not in allowed:
        raise ValueError('SO101 collision/evaluation backend currently supports blue_cube + red_plate; extra obstacles require a collision adapter')
    for name, obj in objects.items():
        pos, q = obj['position'], obj.get('orientation', [1., 0., 0., 0.])
        if len(pos) not in (2, 3) or not all(math.isfinite(float(x)) for x in pos):
            raise ValueError(f'{name}: finite table XY position required')
        if len(pos) == 3 and abs(pos[2]) > 1e-8:
            raise ValueError(f'{name}: Z must be 0 (height is computed from table and collision mesh)')
        if len(q) != 4 or not all(math.isfinite(float(x)) for x in q) or abs(sum(x*x for x in q)-1) > 1e-5 or abs(q[1])+abs(q[2]) > 1e-6:
            raise ValueError(f'{name}: normalized yaw-only wxyz orientation required')
        scale = float(obj.get('scale', 1.))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f'{name}: scale must be finite and positive')
        if 'position_per_env' in obj or 'orientation_per_env' in obj:
            raise ValueError('Use collection episodes for per-environment placement')
    freq = sim.get('sim_config', {})
    if freq.get('control_freq') != 20 or freq.get('sim_freq') != 200:
        raise ValueError('Qualified SO101 backend requires control_freq=20 and sim_freq=200')


def _initial_object_gap(section, path, key, dimensions):
    """Measure edge distance in table XY using the effective collision sizes."""
    from openreal2sim.simulation.maniskill.so101_pickplace.config import scene_task
    from tools.so101_layouts.build_candidates import polygon_gap, rectangle

    objects = section['simulation']['object_placements']
    pair = [objects[name] for name in ('blue_cube', 'red_plate')]
    sizes = tuple((obj['collision_mesh_path'], float(obj.get('scale', 1.))) for obj in pair)
    if sizes not in dimensions:
        _, geom = scene_task(key, path.resolve())
        dimensions[sizes] = (geom.cube_half_extents[:2], geom.target_outer_half)
    footprints = []
    for obj, half in zip(pair, dimensions[sizes]):
        w, _, _, z = obj['orientation']
        footprints.append(rectangle(obj['position'][:2], half, math.degrees(2*math.atan2(z, w))))
    return polygon_gap(*footprints)


def prepare_collection(args, out):
    """Freeze input and resolve shared episode specs without a GPU or data worker."""
    config = load_runner_config(args.config_path)
    manifest_path=args.collection_manifest or args.placement_manifest
    requirements={}
    if manifest_path:
        base=config['local'][args.key]['simulation']['robot_base_pose']
        payload=yaml.safe_load(Path(manifest_path).read_text())
        requirements=payload.get('metadata',{}) if isinstance(payload,dict) else {}
        if requirements.get('coordinate_frame','base_link') != 'base_link':
            raise ValueError('Provide collection coordinates in base_link')
        expected=requirements.get('required_source_config_sha256')
        if expected and hashlib.sha256(Path(args.config_path).read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen collection scene hash differs from the manifest')
    # Do not let global RC5 defaults leak into the SO101 physical contract.
    config = {'keys': [args.key], 'local': {args.key: copy.deepcopy(config['local'][args.key])}}
    task = config['local'][args.key].get('task_type','pick_and_place')
    if getattr(args,'_so101_explicit_task',None) not in (None,task):
        raise ValueError('Explicit task_type disagrees with scene task_type')
    sim = config['local'][args.key]['simulation']
    # Pick-only pairs have their own scene files. Recognize the frozen base
    # binding, while leaving custom layouts and laboratory plans alone.
    calibrated = Path(args.config_path).resolve() == SCENE or (
        requirements.get('required_robot_base_pose') == BASE
        and (requirements.get('coordinate_frame') == 'base_link' or requirements.get('paired') is True)
    )
    if calibrated:
        check_profile(config['local'][args.key])
    gripper = args.gripper_response or ('lelab' if calibrated else 'ideal')
    for arg,field in ((args.task_object_id,'manip_object_id'),(args.task_destination_id,'target_object_id')):
        if arg is not None and arg!=sim.get(field):
            raise ValueError('Explicit task object disagrees with scene '+field)
    sim.pop('unified_planner_backend', None)
    if requirements.get('required_robot_base_pose') is not None and (args.scene or args.task_prompt or args.lerobot_task or args.runtime_sim_patch):
        raise ValueError('Frozen S569 collection does not allow scene, prompt or runtime overrides')
    if args.scene:
        sim['scene_json_path'] = args.scene
    if args.task_prompt:
        sim['task_description'] = args.task_prompt
    _validate_layout(config, args.key)
    # The shared RC5 manifest schema has XYZ. Both robots use automatic table Z.
    for obj in sim['object_placements'].values():
        obj['position'] = [*obj['position'][:2], 0.]
        obj.setdefault('task_semantic_name', obj.get('name', 'object').replace('_', ' '))
    frozen = out/'source_config.yaml'
    frozen.write_text(yaml.safe_dump(config, sort_keys=False))
    options = copy.copy(args)
    options.placement_manifest = manifest_path
    if args.run_mode == 'episode':
        options.placement_seed_start = 0
        options.num_episodes = 1
        options.seed_position_jitter_xy = 0.
    specs = _resolve_episode_specs(options, config_path=frozen, key=args.key, task_object_id='blue_cube')
    request = SimpleNamespace(config_path=frozen, key=args.key,
                              runtime_sim_patch_path=Path(args.runtime_sim_patch) if args.runtime_sim_patch else None)
    groups = {}
    dimensions = {}
    episodes = []
    for spec in specs:
        if spec.object_id != 'blue_cube':
            raise ValueError('SO101 collection object_id must be blue_cube')
        runtime = _clone_runtime_config_with_episode_placement(request, spec, source=config)
        section=runtime['local'][args.key]
        if calibrated and manifest_path and task == 'pick_and_place':
            current=section['simulation']
            centre=current['object_placements']['red_plate']['position'][:2]
            section['release_offset_xy_m']=release_offset(centre,current['robot_base_pose'])
        _validate_layout(runtime, args.key)
        if requirements.get('required_robot_base_pose') is not None:
            actual=runtime['local'][args.key]['simulation']
            if actual['robot_base_pose']!=requirements['required_robot_base_pose']:
                raise ValueError('Robot base differs from frozen S569 pose')
            comparable=copy.deepcopy(actual)
            for name,obj in comparable['object_placements'].items():
                for field in ('position','orientation'):
                    obj[field]=sim['object_placements'][name][field]
            if comparable!=sim:
                raise ValueError('Frozen S569 scene changed beyond object XY/yaw')
            if runtime['local'][args.key].get('expert')!=config['local'][args.key].get('expert'):
                raise ValueError('Frozen S569 expert settings changed')
        cube = runtime['local'][args.key]['simulation']['object_placements']['blue_cube']
        idx = spec.episode_index
        path = out/'episodes'/spec.episode_id/'runtime_config.yaml'
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(runtime, sort_keys=False))
        gap = None
        if task == 'pick_and_place':
            gap = _initial_object_gap(section, path, args.key, dimensions)
            minimum = .020 if calibrated and manifest_path else 0.
            if gap <= 0 or gap < minimum:
                raise ValueError(f'{spec.episode_id}: blue_cube and red_plate need separate footprints '
                                 f'(initial gap {gap*1000:.3f} mm, minimum {minimum*1000:g} mm)')
        case = dict(id=idx, seed=spec.placement_seed if spec.placement_seed is not None else idx,
                    x=cube['position'][0], y=cube['position'][1], yaw=2*math.atan2(cube['orientation'][3],cube['orientation'][0]),
                    runtime_config_path=str(path))
        item=payload['episodes'][idx] if manifest_path and 'episodes' in payload else {}
        if 'source_episode' in item and 'source_dataset' in requirements and 'split' in requirements:
            case.update(source_episode=item['source_episode'],source_dataset=requirements['source_dataset'],
                        source_split=requirements['split'])
        # Same geometry/cameras/controller share one GPU batch. A changed scale,
        # plate pose or mesh rebuilds the scene instead of reusing stale shapes.
        signature = copy.deepcopy(runtime)
        obj = signature['local'][args.key]['simulation']['object_placements']['blue_cube']
        obj.pop('position'); obj.pop('orientation')
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        group = groups.setdefault(digest, dict(config_path=str(path), cases=[]))
        group['cases'].append(case)
        episodes.append(dict(**asdict(spec), case=case, runtime_config_path=str(path), geometry_group=digest,
                             layout_id=item.get('layout_id'), cube_scale=cube.get('scale',1.), initial_gap_m=gap))
    plan = dict(backend='so101_mplib', task_type=task, key=args.key,
                input_config=str(Path(args.config_path).resolve()), episodes=episodes,
                geometry_groups=list(groups.values()), num_envs=args.num_envs,
                lerobot_format=args.lerobot_format, lerobot_export_workers=args.lerobot_export_workers,
                planning_workers=args.planning_workers, gripper_response=gripper,
                action_contract='6 absolute joint targets, radians; 20 Hz')
    (out/'collection_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    return plan


def write_outcomes(out, plan, outcomes):
    out=Path(out)
    atomic_json(out/'outcomes.json', outcomes)
    indexed={row['id']:row for row in outcomes}
    with (out/'coverage.csv.tmp').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','x','y','yaw_degrees','scale','attempted','success','reason','steps','artifact'])
        writer.writeheader()
        for episode in plan['episodes']:
            case=episode['case'];row=indexed.get(case['id'],{})
            scale=episode['cube_scale']
            writer.writerow(dict(id=case['id'],x=case['x'],y=case['y'],yaw_degrees=math.degrees(case['yaw']),scale=scale,
                attempted=bool(row),success=row.get('success',False),reason=row.get('reason','not_attempted'),
                steps=row.get('steps',0),artifact=row.get('artifact','')))
    (out/'coverage.csv.tmp').replace(out/'coverage.csv')


class _Tee:
    def __init__(self, console, logfile, lock):
        self.console,self.logfile,self.lock=console,logfile,lock
    def write(self,text):
        with self.lock:
            self.console.write(text);self.logfile.write(text);self.logfile.flush()
        return len(text)
    def flush(self):
        with self.lock:self.console.flush();self.logfile.flush()


def run_so101(args, argv, unknown=()):
    _validate(args, argv, unknown)
    out = Path(args.output_dir or ('outputs/planner/' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started=time.perf_counter()
    with (out/'run.log').open('w',buffering=1) as logfile:
        lock=threading.Lock()
        with redirect_stdout(_Tee(sys.stdout,logfile,lock)),redirect_stderr(_Tee(sys.stderr,logfile,lock)):
            try:
                code=_run_so101(args, out)
            except BaseException as exc:
                summary_path=out/'summary.json'
                result=json.loads(summary_path.read_text()) if summary_path.exists() else {}
                result.update(status='cancelling' if isinstance(exc,CancellationPending) else ('cancelled' if isinstance(exc,KeyboardInterrupt) else 'failed'),
                    error=type(exc).__name__+': '+str(exc),wall_s=time.perf_counter()-started)
                atomic_json(summary_path, result)
                atomic_json(out/'progress.json', dict(result, updated_at=time.time()))
                if isinstance(exc,KeyboardInterrupt):
                    print('[Collection] CANCELLED; summary='+str(summary_path),flush=True)
                    return 130
                raise
            summary_path=out/'summary.json'
            if summary_path.exists():
                result=json.loads(summary_path.read_text());result['wall_s']=time.perf_counter()-started
                result['successful_demos_per_min']=result.get('successes',0)*60/result['wall_s']
                atomic_json(summary_path, result)
                atomic_json(out/'progress.json', dict(result, updated_at=time.time()))
            return code


def collection_status(out, review_queue):
    path = out/'summary.json'
    status = json.loads(path.read_text()) if path.exists() else {'status':'starting'}
    status.update(updated_at=time.time(), review_encoding=review_queue.stats())
    group = status.get('current_group')
    if group:
        path = out/f'group_{group-1:03d}'/'planning_worker/progress.json'
        if path.exists():
            status['planning'] = json.loads(path.read_text())
    session = status.get('export_recovery_session')
    if session:
        path = Path(session)/'job.json'
        if path.exists():
            job = Path(json.loads(path.read_text())['job'])
            status['export_job'] = str(job)
            for name in ('progress', 'result', 'client_status'):
                path = job/(name+'.json')
                if path.exists():
                    status['export_'+name] = json.loads(path.read_text())
    return status


def _run_so101(args,out):
    plan = prepare_collection(args, out)
    print(f"[Unified] SO101: {len(plan['episodes'])} episodes, {len(plan['geometry_groups'])} geometry groups, num_envs={args.num_envs}; {out}", flush=True)
    if args.dry_run:
        return 0
    from openreal2sim.learning.so101.dataset_io.client import DatasetSession, client_from_args
    session = None
    if not args.no_lerobot:
        session = DatasetSession(args.lerobot_output or out/'lerobot', client_from_args(args), args.lerobot_repo_id)
    from openreal2sim.learning.so101.dataset_io.video_queue import VideoEncodingQueue
    review_queue = VideoEncodingQueue(max_jobs=len(plan['episodes']))
    stopped = threading.Event()
    def heartbeat():
        while not stopped.is_set():
            atomic_json(out/'progress.json', collection_status(out, review_queue))
            stopped.wait(2)
    thread = threading.Thread(target=heartbeat, name='collection-status', daemon=True)
    thread.start()
    try:
        return _collect_groups(args, out, plan, session, review_queue)
    finally:
        stopped.set(); thread.join()

        # The collection owns the queue. Individual GPU groups borrow it and
        # release their physics worlds without cancelling completed videos.
        review_queue.abort()
        path=out/'summary.json'
        result=json.loads(path.read_text()) if path.exists() else {}
        result['review_encoding']=review_queue.stats()
        if session is not None and result.get('status')!='complete':
            result['export_recovery_session']=str(session.staging)
        atomic_json(path, result)


def _collect_groups(args,out,plan,session,review_queue):
    from openreal2sim.simulation.maniskill.so101_pickplace.bounded.executor import run
    outcomes, summaries = [], []
    def log(message):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] [Collection] {message}", flush=True)
    total=len(plan['episodes']);group_count=len(plan['geometry_groups'])
    recovery_errors = []
    seen = {}
    def snapshot(group_index=None):
        result = dict(status='collecting', attempts=len(outcomes), successes=sum(r['success'] for r in outcomes),
                      requested_episodes=total, groups=summaries, current_group=group_index,
                      format=args.lerobot_format, lerobot_dataset=None, recovery_errors=recovery_errors)
        if session is not None and hasattr(session, 'staging'):
            result['export_recovery_session'] = str(session.staging)
        atomic_json(out/'summary.json', result)
    def accept(row, *, recovering=False):
        if row['id'] in seen:
            if seen[row['id']] != row['artifact']:
                raise ValueError(f"Duplicate case with different artifact: {row['id']}")
            return
        if session is not None and row['success']:
            try:
                if recovering:
                    from openreal2sim.learning.so101.dataset_io.streaming import load_raw_episode
                    from openreal2sim.learning.so101.contract import validate_raw, CAMERAS
                    import numpy as np
                    path = Path(row['artifact'])
                    metadata = json.loads((path/'metadata.json').read_text())
                    if metadata.get('collection_kind', 'planner') != 'planner':
                        raise ValueError('Recovery requires qualified planner data')
                    with load_raw_episode(path) as raw:
                        validate_raw(raw, metadata)
                        # Require readable first/terminal frames, not just stream metadata.
                        for cam in CAMERAS.values():
                            raw[cam][0]; raw[cam][-1]
                        if not np.array_equal(raw['terminal_measured_state'],raw['next_measured_state'][-1]):
                            raise ValueError('Terminal state mismatch')
                session.add(row['artifact'])
            except Exception as exc:
                if not recovering:
                    raise
                recovery_errors.append(dict(id=row['id'], artifact=row['artifact'], error=str(exc)))
        seen[row['id']] = row['artifact']
        outcomes.append(row)
        write_outcomes(out, plan, outcomes)
        snapshot(idx+1)
    snapshot()
    for idx, group in enumerate(plan['geometry_groups']):
        log(f"group={idx+1}/{group_count} START cases={len(group['cases'])} GPU_envs={min(args.num_envs,len(group['cases']))} completed={len(outcomes)}/{total}; videos={review_queue.stats()}")
        manifest = out/f'group_{idx:03d}.json'
        manifest.write_text(json.dumps({'cases': group['cases']}, indent=2)+'\n')
        run_out = out/f'group_{idx:03d}'
        snapshot(idx+1)
        try:
            summary = run(manifest, run_out, n=min(args.num_envs, len(group['cases'])),
                          raw=session is not None or getattr(args, 'so101_raw_rgb', False),
                          recovery_home=getattr(args, 'so101_recovery_home', None), timeout=args.planning_timeout, scene_key=args.key,
                          config_path=group['config_path'], headless=args.headless,
                          gripper_response=plan['gripper_response'],
                          instruction=args.lerobot_task or args.task_prompt,planning_workers=args.planning_workers,
                          review_queue=review_queue, on_episode=accept)
        except BaseException:
            # Reconcile durable group results if a crash happened between saving
            # an artifact and invoking the collection callback. Never glob raw dirs.
            path = run_out/'outcomes.json'
            if path.exists():
                for row in json.loads(path.read_text()):
                    accept(row, recovering=True)
            raise
        rows = json.loads((run_out/'outcomes.json').read_text())
        for row in rows:
            accept(row)
        summaries.append(summary)
        write_outcomes(out, plan, outcomes)
        log(f"group={idx+1}/{group_count} FINISHED completed={len(outcomes)}/{total} accepted={sum(r['success'] for r in outcomes)}")
        if summary.get('cancelled'):
            break
    successes = sum(row['success'] for row in outcomes)
    cancelled=len(outcomes)<total or any(g.get('cancelled') for g in summaries)
    result = dict(attempts=len(outcomes), successes=successes, requested_episodes=len(plan['episodes']),
                  full_success_rate=successes/len(outcomes) if outcomes else 0., groups=summaries,
                  lerobot_dataset=None, format=args.lerobot_format, status='videos_pending', recovery_errors=recovery_errors)
    if session is not None and hasattr(session, 'staging'):
        result['export_recovery_session'] = str(session.staging)
    # A controlled planning failure is a dataset-generation outcome, not a crash.
    # Keep every attempted placement, including rejected episodes, in outcomes.
    atomic_json(out/'summary.json', result)
    if cancelled:
        review_queue.abort()
    else:
        log(f'VIDEOS_FINALIZE {review_queue.stats()}')
        started=time.perf_counter()
        result['review_encoding']=review_queue.close()
        result['review_finalize_wall_s']=time.perf_counter()-started
        result['status']='export_pending' if session is not None else 'recorded'
        atomic_json(out/'summary.json', result)
    if session is not None and not cancelled:
        log(f'EXPORT_START format={args.lerobot_format} accepted={successes}; writing videos/Parquet, then validating dataset')
        result['export_recovery_session'] = str(session.staging) if hasattr(session, 'staging') else None
        atomic_json(out/'summary.json', result)
        result['lerobot_dataset'] = session.close()
        atomic_json(out/'summary.json', result)
    result['status']='cancelled' if cancelled else 'complete'
    if cancelled and session is not None:result['export_recovery_session']=str(session.staging)
    atomic_json(out/'summary.json', result)
    label='DONE' if result['status']=='complete' else 'CANCELLED'
    log(f"{label} completed={len(outcomes)}/{total} accepted={successes}; dataset={result['lerobot_dataset']}; summary={out/'summary.json'}")
    return 130 if cancelled else (0 if successes else 3)
