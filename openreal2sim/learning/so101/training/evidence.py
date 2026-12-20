"""Small, dependency-light checks shared by training and defense reporting."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(text);tmp.replace(path)


def record_training_start(root):
    """Keep the original UTC start when a run is resumed."""
    path = Path(root) / 'training_start.json'
    if not path.exists():
        save_json(path, {'started_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})


class JsonlLog:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
    def write(self,row):
        text=json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'
        with self.path.open('a') as f:f.write(text);f.flush()


def evaluation_split(split):
    """Resolve an immutable, separately stored evaluation dataset's split."""
    ref=split.get('external_evaluation')
    if ref is None:return split
    required={'root','repo_id','video_backend','split_manifest','split_sha256'}
    if set(ref)!=required:raise ValueError('Invalid external evaluation reference')
    if digest(ref['split_manifest'])!=ref['split_sha256']:
        raise ValueError('External evaluation split hash changed')
    old=json.loads(Path(ref['split_manifest']).read_text())
    if old.get('external_evaluation'):raise ValueError('Nested external evaluation is unsupported')
    if old.get('train_only'):raise ValueError('A train-only dataset cannot supply external heldouts')
    validate_split(old,[int(i) for i in old['groups']])
    if old['status']!='FROZEN':raise ValueError('External evaluation must be frozen')
    return old


def probe_split(split):
    # Episode numbers are local to each root; equal numeric IDs are not leakage.
    return dict(split,validation=evaluation_split(split)['validation'])


def simulation_test(scene):
    """Bind the simulated test to its scene without assigning LeRobot episode IDs."""
    import yaml

    scene = Path(scene)
    config = yaml.safe_load(scene.read_text())
    keys = [k for k in config["keys"] if k.startswith("episode_")]
    if not keys or len(set(keys)) != len(keys) or not set(keys).issubset(config["local"]):
        raise ValueError("Invalid simulation test layouts")
    return dict(scene=str(scene), scene_sha256=digest(scene), keys=keys)


def validate_split(split,available):
    if split.get('status') not in ('FROZEN','SMOKE'):raise ValueError('Split must be FROZEN or explicitly SMOKE')
    available=set(available)
    sets={k:set(split[k]) for k in ['train','validation','test']}
    external=split.get('external_evaluation')
    train_only=split.get('train_only',False)
    if type(train_only) is not bool:raise ValueError('train_only must be boolean')
    sim_test = 'simulation_test' in split
    if sim_test:
        ref = split['simulation_test']
        if (split['status'] != 'FROZEN' or train_only or 'external_evaluation' in split or sets['test']
                or (sets['train'] | sets['validation']) != available):
            raise ValueError('A separate simulation test requires a complete local train/validation split')
        if not isinstance(ref, dict) or not ref.get('scene') or ref != simulation_test(ref['scene']):
            raise ValueError('Missing or changed simulation test layouts')
    if train_only:
        if sets['validation'] or sets['test'] or 'external_evaluation' in split:
            raise ValueError('train_only excludes local and external heldouts')
        if not available or sets['train']!=available:
            raise ValueError('train_only must include every episode')
    if external:
        if sets['validation'] or sets['test']:raise ValueError('External evaluation requires empty local heldouts')
        old=evaluation_split(split)
        heldout={old['groups'][str(i)] for k in ('validation','test') for i in old[k]}
        if heldout & {split['groups'][str(i)] for i in sets['train']}:
            raise ValueError('Scene group leakage into external heldouts')
    if not train_only and not external:
        if not sets['validation']:raise ValueError('Need train and validation episodes')
        if split['status']=='FROZEN' and not sets['test'] and not sim_test:raise ValueError('Frozen experiment needs test episodes')
    if not sets['train']:raise ValueError('Need train episodes')
    seen=set();groups=set()
    for name,ids in sets.items():
        if len(ids)!=len(split[name]):raise ValueError('Duplicate episodes in split')
        if seen&ids:raise ValueError('Episode overlap across splits')
        if ids-available:raise ValueError('Unknown episode in split')
        seen|=ids
        if any(str(i) not in split['groups'] for i in ids):raise ValueError('Missing group assignment')
        g={split['groups'][str(i)] for i in ids}
        if any(not isinstance(x,str) or not x.strip() for x in g):raise ValueError('Invalid group label')
        if g&groups:raise ValueError('Scene group leakage across splits')
        groups|=g
    return {'scientific_comparison_eligible':split['status']=='FROZEN',
            'episodes':{k:len(v) for k,v in sets.items()},'group_disjoint':True,
            **({'simulation_test_layouts':len(split['simulation_test']['keys'])} if sim_test else {}),
            'evaluation_storage':'none' if train_only else 'external' if external else 'local',
            'group_assignment_quality':('all episodes in train, no heldouts' if train_only else
                                        'user-defined; geometric correctness requires review')}


def validate_contract(contract,features,fps):
    if contract['fps']!=fps:raise ValueError('Contract fps mismatch')
    for name,key in [('action','action'),('state','observation.state')]:
        c=contract[name];f=features[key]
        if c['names']!=f['names']:raise ValueError('Joint order/name mismatch: '+key)
        if f['shape']!=[len(c['names'])] or len(c['units'])!=len(c['names']):raise ValueError('Contract dimension mismatch')
        if any(u not in ('rad','deg','percent','m') for u in c['units']):raise ValueError('Unsupported units')
    a=contract['action']
    if a['representation']=='absolute_tcp_pose_target':
        if (a['names']!=['tcp_x','tcp_y','tcp_z','tcp_rx','tcp_ry','tcp_rz','gripper']
            or a['units']!=['m']*3+['rad']*4 or a.get('frame')!='robot_base'
            or a.get('rotation')!='rotvec' or a.get('tcp')!='fixed_expert_reference'):
            raise ValueError('Unqualified TCP action contract')
    elif a['representation']!='absolute_joint_position_target':
        raise ValueError('BC contract expects absolute joint or qualified TCP targets')
    elif 'm' in a['units']:raise ValueError('Joint targets cannot use metres')
    if 'm' in contract['state']['units']:raise ValueError('Joint state cannot use metres')
    if contract['state']['representation']!='measured_joint_position':raise ValueError('Expected measured joint state')


def numeric_stats(values):
    a=np.asarray(values,dtype=np.float64)
    if a.ndim==1:a=a[:,None]
    if not len(a) or not np.isfinite(a).all():raise ValueError('Nonfinite or empty numerical data')
    s={k:f(a,axis=0).tolist() for k,f in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std)]}
    s['count']=[len(a)]
    for q in [.01,.1,.5,.9,.99]:s[f'q{int(q*100):02d}']=np.quantile(a,q,axis=0).tolist()
    return s


def action_metrics(pred,target,valid,names,units):
    pred,target,valid=np.asarray(pred),np.asarray(target),np.asarray(valid,dtype=bool)
    if pred.shape!=target.shape or pred.shape[:-1]!=valid.shape or pred.shape[-1]!=len(names) or len(names)!=len(units):raise ValueError('Metric shape mismatch')
    e=(pred-target)[valid]
    if not len(e) or not np.isfinite(e).all():raise ValueError('No valid finite targets')
    return {'valid_targets':len(e),'per_joint':{name:{'unit':u,'rmse':float(np.sqrt(np.mean(e[:,i]**2))),
            'mae':float(np.mean(abs(e[:,i]))),'p95_abs':float(np.percentile(abs(e[:,i]),95)),
            'max_abs':float(abs(e[:,i]).max())} for i,(name,u) in enumerate(zip(names,units))}}


@contextmanager
def preserved_rng():
    import torch
    py=random.getstate();npstate=np.random.get_state()
    devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):yield
    finally:random.setstate(py);np.random.set_state(npstate)


def summarize_outcomes(rows,expected_case_ids):
    ids=[str(r['case_id']) for r in rows];expected=set(map(str,expected_case_ids))
    if len(set(ids))!=len(ids):raise ValueError('Duplicate case IDs; assign distinct IDs to repeated trials')
    if set(ids)!=expected:raise ValueError('Unexpected or missing evaluation attempts')
    if not rows:raise ValueError('Empty evaluation is NOT_RUN, not zero success')
    if any(type(r['success']) is not bool for r in rows):raise ValueError('success must be boolean')
    n=len(rows);s=sum(r['success'] for r in rows);p=s/n;z=1.959963984540054
    den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return {'successes':s,'attempts':n,'success_rate':p,'ci95':[max(0.,mid-half),min(1.,mid+half)],
            'interval':'Wilson binomial; assumes independent attempts',
            'failures_by_stage':dict(Counter(r.get('failure_stage') or 'unclassified' for r in rows if not r['success']))}


def publish_permissions(root, owner_root):
    """Publish only this newly created run; safetensors defaults to owner-only files."""
    import os
    root=Path(root);owner=Path(owner_root).stat()
    for path in [root,*root.rglob('*')]:
        if path.is_symlink():continue
        path.chmod(0o755 if path.is_dir() else 0o644)
        if os.geteuid()==0:
            os.chown(path,owner.st_uid,owner.st_gid)
