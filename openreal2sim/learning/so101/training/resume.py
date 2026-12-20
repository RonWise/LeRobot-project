"""Checkpoint-bound continuation for the single-process, deterministic BC loader."""
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import sys
import uuid

import numpy as np
from .evidence import digest, save_json, preserved_rng

MANIFEST = Path('training_state/so101_resume.json')
SCHEMA_VERSION = 2


class TrainingPaused(Exception):
    """A complete checkpoint was published at the requested stopping boundary."""


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def snapshot_datasets(spec, split):
    """Hash current contents at startup/resume, never at every checkpoint."""
    from .data import file_inventory
    roots={'training':spec['dataset']['root']}
    if split.get('external_evaluation'):
        roots['external_evaluation']=split['external_evaluation']['root']
    result={}
    for name,value in roots.items():
        root=Path(value)
        if not root.is_dir():raise ValueError('Dataset directory missing: '+str(root))
        sidecar=root.with_name(root.name+'.diagnostics')/'so101_contract.json'
        result[name]={'root':str(root.resolve()),'inventory':file_inventory(root),
                      'source_contract_sha256':digest(sidecar) if sidecar.exists() else None}
    return result


def runtime_snapshot():
    # Bind the actual editable package: model, processors, configs and decoders.
    lerobot=importlib.import_module('lerobot')
    paths=list(Path(__file__).parent.parent.rglob('*.py'))
    for root in lerobot.__path__:
        paths.extend(Path(root).rglob('*.py'))
    versions={}
    for name in ('torch','lerobot','transformers','accelerate','numpy','datasets',
                 'safetensors','torchcodec','av','torchvision','tokenizers','Pillow',
                 'pyarrow','scipy','draccus'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    return {'sources':{str(p.resolve()):digest(p) for p in sorted(set(paths))},
            'versions':versions, 'python':sys.version}


def binding(spec, split, contract, *, datasets=None):
    runtime=runtime_snapshot()
    paths=[]
    for key in ('split_manifest','contract'):
        paths.append(Path(spec[key]))
    for key in ('replay_sampling','validation'):
        if spec.get(key,{}).get('manifest'):paths.append(Path(spec[key]['manifest']))
    if spec.get('replay_sampling',{}).get('correction_windows'):
        paths.append(Path(spec['replay_sampling']['correction_windows']))
    runtime['sources'].update({str(p.resolve()):digest(p) for p in paths})
    datasets=snapshot_datasets(spec,split) if datasets is None else datasets
    return {'spec':canonical_hash(spec),'split':canonical_hash(split),'contract':canonical_hash(contract),
            **runtime,
            'datasets':{name:{'root':row['root'],
                              'inventory_sha256':canonical_hash(row['inventory']),
                              'source_contract_sha256':row['source_contract_sha256']}
                        for name,row in datasets.items()}}


def gaussian_cache():
    # The pinned stock serializer drops Python's Gaussian cache and rounds NumPy's.
    return {'python':random.getstate()[2], 'numpy':float(np.random.get_state()[4])}


def restore_training_rng(checkpoint, state):
    from lerobot.utils.random_utils import load_rng_state
    load_rng_state(Path(checkpoint)/'training_state')
    cache=state['gaussian_cache']
    py=random.getstate();random.setstate((py[0],py[1],cache['python']))
    ns=np.random.get_state();np.random.set_state((*ns[:4],cache['numpy']))


def commit_checkpoint(checkpoint, save_callback, state):
    """Publish the directory only after every file and the commit marker exist."""
    checkpoint=Path(checkpoint)
    if checkpoint.exists():raise FileExistsError('Refusing to overwrite checkpoint: '+str(checkpoint))
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    staging=checkpoint.parent/('.'+checkpoint.name+'.incomplete-'+uuid.uuid4().hex)
    staging.mkdir()
    with preserved_rng():
        save_callback(staging)
        state=dict(state, schema_version=SCHEMA_VERSION,
                   files={str(f.relative_to(staging)):digest(f) for f in staging.rglob('*') if f.is_file()})
        save_json(staging/MANIFEST,state)
        # An interrupted staging directory remains available for diagnosis, never resume.
        staging.rename(checkpoint)
    return state


def read_checkpoint(checkpoint):
    checkpoint=Path(checkpoint)
    marker=checkpoint/MANIFEST
    if not marker.is_file():raise ValueError('Checkpoint lacks a complete SO101 resume manifest: '+str(checkpoint))
    state=json.loads(marker.read_text())
    if state.get('schema_version')!=SCHEMA_VERSION or type(state.get('step')) is not int or state['step']<0:
        raise ValueError('Invalid or legacy resume manifest; content-bound schema v2 required')
    if not state.get('files'):raise ValueError('Empty resume checkpoint')
    for name,expected in state['files'].items():
        f=checkpoint/name
        if not f.resolve().is_relative_to(checkpoint.resolve()) or not f.is_file() or digest(f)!=expected:
            raise ValueError('Checkpoint file/hash mismatch: '+name)
    return state


def resolve_resume(spec, split, contract, requested):
    root=Path(spec['output_dir']).resolve();folder=root/'checkpoints'
    candidates=sorted((p for p in folder.glob('*') if p.name.isdigit() and (p/MANIFEST).is_file()),key=lambda p:int(p.name))
    if requested=='latest':
        if not candidates:raise ValueError('No complete SO101 checkpoint available for resume')
        checkpoint=candidates[-1]
    else:checkpoint=Path(requested).resolve()
    if checkpoint.parent!=folder or not checkpoint.name.isdigit():
        raise ValueError('Resume checkpoint must belong to this experiment/checkpoints')
    if candidates and int(checkpoint.name)<max(int(p.name) for p in candidates):
        raise ValueError('Resume only the latest committed checkpoint; older checkpoints require a new experiment')
    return validate_training_checkpoint(spec,split,contract,checkpoint)


def validate_training_checkpoint(spec, split, contract, checkpoint):
    """Validate a committed training state without requiring it to be the latest.

    Used by evaluation as well as resume. Does not load policy/optimizer tensors.
    """
    checkpoint=Path(checkpoint).resolve()
    if checkpoint.parent!=(Path(spec['output_dir'])/'checkpoints').resolve() or not checkpoint.name.isdigit():
        raise ValueError('Checkpoint must belong to this training experiment/checkpoints')
    state=read_checkpoint(checkpoint)
    datasets=snapshot_datasets(spec,split)
    current=binding(spec,split,contract,datasets=datasets)
    if state.get('binding',{}).get('datasets')!=current['datasets']:
        raise ValueError('Resume dataset contents or exporter sidecar changed since this experiment started')
    if state.get('binding')!=current:
        raise ValueError('Resume config, split, contract, source code or library version changed')
    step=state['step']
    if int(checkpoint.name)!=step or not 0<step<=spec['training']['steps']:
        raise ValueError('Resume needs a checkpoint within the training budget matching its directory step')
    if not isinstance(state.get('frozen_parameters'),dict):
        raise ValueError('Resume checkpoint lacks the original frozen parameter baseline')
    if not state.get('sampler') or state['sampler']['completed_batches']!=step:
        raise ValueError('Resume needs a qualified sampler at the committed update')
    saved_step=json.loads((checkpoint/'training_state/training_step.json').read_text())['step']
    if saved_step!=step:raise ValueError('Optimizer update and sampler checkpoint disagree')
    schedule=json.loads((checkpoint/'training_state/scheduler_state.json').read_text())
    if schedule['last_epoch']!=step:raise ValueError('Scheduler and optimizer update disagree')
    exposure=state['episode_exposure']
    if (state['samples_seen']!=step*spec['training']['batch_size']
        or sum(exposure.values())!=state['samples_seen']
        or any(int(i) not in split['train'] for i in exposure)):
        raise ValueError('Resume sample exposure does not match the committed update')
    from .real_provenance import validate_evidence, validate_checkpoint_evidence
    proof=validate_evidence(spec,state['binding'],Path(spec['output_dir'])/'evidence',
                            expected=state.get('real_provenance'))
    validate_checkpoint_evidence(proof,checkpoint,state)
    return dict(state,checkpoint=str(checkpoint),_datasets_snapshot=datasets)


def validate_stop_step(step, start, total, save_freq):
    if step is not None and (type(step) is not int or not start<step<=total or step%save_freq):
        raise ValueError('--stop-after-step must be after the resumed step, within the full budget, and a multiple of save_freq')


@contextmanager
def training_lock(output_dir):
    root=Path(output_dir);root.parent.mkdir(parents=True,exist_ok=True)
    with (root.parent/('.'+root.name+'.training.lock')).open('a+') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This training output already has an active writer') from None
        try:
            handle.seek(0);handle.truncate();handle.write(str(os.getpid()));handle.flush()
            yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def archive_uncommitted(evidence, step, archive):
    """Retain committed metrics; keep later/partial log rows in the resume archive."""
    evidence,archive=Path(evidence),Path(archive)
    for name in ('train_metrics.jsonl','validation.jsonl','checkpoints.jsonl'):
        p=evidence/name
        if not p.exists():continue
        keep=[];tail=[];broken=False;original=p.read_text()
        for line in original.splitlines(keepends=True):
            try:row=json.loads(line) if not broken else None
            except json.JSONDecodeError:broken=True;row=None
            if isinstance(row,dict) and type(row.get('step')) is int and row['step']<=step:
                keep.append(line.rstrip('\r\n')+'\n')
            else:tail.append(line)
        if tail:
            archive.mkdir(parents=True,exist_ok=True)
            (archive/name).write_text(''.join(tail))
        if ''.join(keep)!=original:
            tmp=p.with_suffix('.resume.tmp');tmp.write_text(''.join(keep));tmp.replace(p)
    for p in (evidence/'predictions').glob('*'):
        match=re.search(r'_(\d{6,})(?:_|\.)',p.name)
        if match and int(match.group(1))>step:
            dest=archive/'predictions';dest.mkdir(parents=True,exist_ok=True);p.rename(dest/p.name)
    for name in ('status.json','frozen_after.json','episode_exposure_final.json','training_curves.png',
                 'train_metrics.csv','action_errors.png','action_errors.csv','task_space_errors.png','task_space_errors.csv'):
        p=evidence/name
        if p.exists():
            archive.mkdir(parents=True,exist_ok=True);p.rename(archive/name)


def reconcile_checkpoint_log(evidence, state):
    """Recover a log append interrupted after publication; idempotent by step."""
    p=Path(evidence)/'checkpoints.jsonl'
    rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    rows=[row for row in rows if row['step']!=state['step']]
    rows.append({'step':state['step'],'path':state['checkpoint'],'files':state['files']})
    rows.sort(key=lambda row:row['step'])
    content=''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in rows)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists() or p.read_text()!=content:
        tmp=p.with_suffix('.resume.tmp');tmp.write_text(content);tmp.replace(p)
