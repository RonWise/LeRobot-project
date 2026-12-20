"""Pure contracts shared by simulator, exporter and trainer. No privileged policy inputs."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
FOCUS_STAGES=('INITIAL_LIFT','PREGRASP','OPEN_PREGRASP','DESCEND')


def local_path(path):
    p=Path(path)
    return ROOT/str(p)[5:] if str(p).startswith('/app/') else p


def sha(path):
    h=hashlib.sha256()
    with local_path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def command_digest(command):
    a=np.asarray(command,dtype='<f4')
    if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError('Expected six finite joint targets')
    return hashlib.sha256(a.tobytes()).hexdigest()


@dataclass(frozen=True)
class Trigger:
    min_step:int=40
    max_height:float=.065
    min_height:float=.035
    xy_error:float=.005
    yaw_error_deg:float=10.
    max_cube_speed:float=.015
    max_cube_angular_speed:float=.2
    max_cube_upright_deg:float=10.
    max_support_error:float=.004
    max_xy_error:float=.06

    def __post_init__(self):
        if type(self.min_step) is not int or self.min_step<0:raise ValueError('Invalid trigger step')
        for k,v in vars(self).items():
            if k!='min_step' and (not np.isfinite(v) or v<=0):raise ValueError('Invalid trigger '+k)
        if self.min_height>=self.max_height or self.xy_error>=self.max_xy_error:raise ValueError('Invalid trigger limits')


def decide(state,previous,trigger):
    """No forced historical frame; reject unsafe states rather than resetting them."""
    for key in ('terminal','failed','forbidden'):
        if state[key]:return 'reject_'+key
    if state['step']<trigger.min_step or previous is None:return None
    if state['grip'] or state['lifted'] or state['released']:return None
    values=[state[k] for k in ('tcp_height','xy_error','yaw_error_deg','cube_speed','cube_angular_speed','cube_upright_deg','cube_support_error')]
    if not np.isfinite(values).all():return 'reject_nonfinite'
    wrong=state['xy_error']>trigger.xy_error or state['yaw_error_deg']>trigger.yaw_error_deg
    descending=state['tcp_height']<previous['tcp_height']-1e-5
    if not wrong or not descending or state['tcp_height']>trigger.max_height:return None
    for flag in ('jaw_contact',):
        if state[flag]:return 'reject_'+flag
    for value,limit in [('cube_speed',trigger.max_cube_speed),('cube_angular_speed',trigger.max_cube_angular_speed),
                        ('cube_upright_deg',trigger.max_cube_upright_deg),('cube_support_error',trigger.max_support_error),
                        ('xy_error',trigger.max_xy_error)]:
        if state[value]>limit:return 'reject_'+value
    if state['tcp_height']<trigger.min_height:return 'reject_low_clearance'
    return 'takeover'


def validate_continuation(raw,metadata):
    """Additional mandatory gate, including when a caller disables ordinary success checks."""
    if metadata.get('collection_kind')!='dagger_expert':raise ValueError('Expected dagger_expert')
    outcome=metadata.get('outcome',{});c=metadata.get('continuation',{})
    if outcome.get('success') is not True or outcome.get('final_info',{}).get('success') is not True or outcome.get('final_info',{}).get('fail'):
        raise ValueError('DAgger needs independent full-task success')
    if c.get('parent_split')!='train' or type(c.get('parent_episode')) is not int or c['parent_episode']<0:
        raise ValueError('DAgger parent must be TRAIN')
    if c.get('home_preserved') is not True or np.asarray(c.get('original_home_qpos')).shape!=(6,):raise ValueError('Original home not preserved')
    if not np.isfinite(c['original_home_qpos']).all():raise ValueError('Invalid original home')
    n=len(raw['commanded_action']);sources=np.asarray(raw.get('action_source',[]))
    if n==0 or sources.shape!=(n,) or not np.all(sources=='expert'):raise ValueError('Every target must belong to expert')
    if type(c.get('takeover_step')) is not int or c['takeover_step']<0:raise ValueError('Invalid takeover tick')
    if not np.array_equal(raw.get('global_step'),np.arange(c['takeover_step'],c['takeover_step']+n)):
        raise ValueError('Discontinuous expert control clock')
    if np.asarray(raw['clipping_flag']).any():raise ValueError('Clipped correction targets')
    if 'applied_action' in raw and not np.array_equal(raw['applied_action'],raw['commanded_action']):
        raise ValueError('Expert applied action differs from validated command')
    if 'measured_state' in raw and 'next_measured_state' in raw and not np.array_equal(raw['measured_state'][1:],raw['next_measured_state'][:-1]):
        raise ValueError('Discontinuous expert measured state')
    receipts=c.get('validation_receipts',[])
    if len(receipts)!=n:raise ValueError('Missing per-command collision validation')
    for q,r in zip(raw['commanded_action'],receipts):
        if (r.get('success') is not True or r.get('validation_samples',0)<=0 or r.get('collisions') or
            r.get('command_sha256')!=command_digest(q)):
            raise ValueError('Invalid or stale expert command receipt')
    return n


def read_protocol(path,*,verify_files=True):
    p=json.loads(local_path(path).read_text())
    if p.get('schema_version')!=1 or p.get('purpose')!='TRAIN_DAGGER' or p.get('num_envs')!=1:
        raise ValueError('Expected single-environment TRAIN_DAGGER protocol')
    if (p.get('H'),p.get('K'),p.get('control_hz'))!=(50,20,20):raise ValueError('Unqualified policy execution contract')
    Trigger(**p['trigger'])
    if not 0<p['accepted_target']<=p['attempt_cap'] or len(p['cases'])!=p['attempt_cap']:raise ValueError('Invalid collection budget')
    ids=[c['id'] for c in p['cases']]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate attempts')
    if any(c['parent_split']!='train' for c in p['cases']):raise ValueError('Held-out parent forbidden')
    from .prepare import validate_parents
    validate_parents(p)
    from .prepare import repo_path
    required={repo_path(v) for v in p['parent'].values()} | {p['policy_contract'],p['checkpoint']+'/model.safetensors'} | {c['config'] for c in p['cases']}
    if not required<=set(p['source_hashes']):raise ValueError('Unbound protocol inputs')
    if p['source_hashes'][p['checkpoint']+'/model.safetensors']!=p['checkpoint_sha256']:raise ValueError('Checkpoint digest mismatch')
    from .dependencies import runtime_sources,scene_dependencies,verify_dependencies
    runtime=runtime_sources()
    for case in p['cases']:
        runtime.update(scene_dependencies(local_path(case['config']),case['scene_key']))
    # Recompute the closure instead of trusting an incomplete declared file list.
    verify_dependencies(p,runtime,verify_files=False)
    if verify_files:
        for name,value in p['source_hashes'].items():
            if sha(name)!=value:raise ValueError('Frozen input changed: '+name)
    return p
