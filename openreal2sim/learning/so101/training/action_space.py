"""Explicit numeric action view over immutable LeRobot v3 source data.

Only targets change; LeRobot retains responsibility for timestamp lookup,
chunk boundaries, padding, video decoding, and the original measured state.
"""
from copy import deepcopy
from pathlib import Path
import json
import importlib
import numpy as np
from .evidence import digest, numeric_stats, validate_contract

TCP_NAMES=['tcp_x','tcp_y','tcp_z','tcp_rx','tcp_ry','tcp_rz','gripper']


def check_action_space_dependencies():
    try:
        importlib.import_module('scipy.spatial.transform')
    except ImportError as exc:
        raise RuntimeError('Paired action training requires SciPy; run bash docker/setup_learning.sh in the learning container') from exc


def validate_action_space(spec, contract, info):
    cfg=spec.get('action_space')
    if cfg is None:return info
    if cfg['kind'] not in ('joint_absolute','tcp_absolute'):
        raise ValueError('Unknown action space')
    if spec['normalization']!='train':raise ValueError('Paired action experiment requires train normalization')
    source=json.loads(Path(cfg['source_contract']).read_text())
    validate_contract(source,info['features'],info['fps'])
    from ..tcp_contract import JOINTS
    for key in ('state','action'):
        if source[key]['names']!=list(JOINTS) or source[key]['units']!=['rad']*6:
            raise ValueError('Paired source requires qualified SO101 URDF radians: '+key)
    if source['action']['representation']!='absolute_joint_position_target':
        raise ValueError('Paired source requires absolute joint targets')
    for key in ('state','fps','coordinate_mapping'):
        if contract.get(key)!=source.get(key):raise ValueError('Unchanged source contract differs: '+key)
    if cfg['kind']=='joint_absolute' and contract['action']!=source['action']:
        raise ValueError('Joint action contract differs from source; no conversion is implemented')
    for key in ('labels','urdf'):
        if digest(cfg[key])!=cfg[key+'_sha256']:raise ValueError(key+' hash changed')
    if spec['policy']['n_action_steps']!=20:raise ValueError('Paired protocol freezes K=20')
    expected='absolute_tcp_pose_target' if cfg['kind']=='tcp_absolute' else 'absolute_joint_position_target'
    if contract['action']['representation']!=expected:raise ValueError('Action representation mismatch')
    result=deepcopy(info)
    if cfg['kind']=='tcp_absolute':
        result['features']['action'].update(names=TCP_NAMES,shape=[7])
        from ..tcp_contract import URDFKinematics
        model=URDFKinematics(cfg['urdf'])
        for key in ('body_tcp','hf_to_tcp'):
            if key not in contract['action'] or not np.allclose(contract['action'][key],getattr(model,key),atol=1e-12,rtol=0):
                raise ValueError('TCP transform mismatch: '+key)
    validate_contract(contract,result['features'],result['fps'])
    return result


def _labels(cfg):
    with np.load(cfg['labels'],allow_pickle=False) as z:
        a={k:z[k] for k in ('index','episode_index','joint','tcp')}
    if len(np.unique(a['index']))!=len(a['index']):raise ValueError('Duplicate label indices')
    n=len(a['index'])
    if a['joint'].shape!=(n,6) or a['tcp'].shape!=(n,7) or a['episode_index'].shape!=(n,):
        raise ValueError('Invalid label shapes')
    if not np.isfinite(a['joint']).all() or not np.isfinite(a['tcp']).all():raise ValueError('Nonfinite labels')
    order=np.argsort(a['index'])
    return {k:v[order] for k,v in a.items()}


def bind_actions(dataset,cfg):
    """Change the in-memory Arrow column, including all future/padded chunk queries."""
    if not cfg:return dataset
    if cfg['kind'] not in ('joint_absolute','tcp_absolute'):raise ValueError('Unknown action space')
    from datasets import Sequence, Value
    from lerobot.datasets.utils import hf_transform_to_torch
    a=_labels(cfg)
    source=dataset.hf_dataset.with_format(None)
    indices=np.asarray(source['index'],dtype=np.int64)
    offsets=np.searchsorted(a['index'],indices)
    if np.any(offsets>=len(a['index'])) or not np.array_equal(a['index'][offsets],indices):
        raise ValueError('Missing source frame in frozen action labels')
    if not np.array_equal(np.asarray(source['action'],np.float32),a['joint'][offsets]):
        raise ValueError('Frozen labels do not match source joint commands')
    if not np.array_equal(np.asarray(source['episode_index']),a['episode_index'][offsets]):
        raise ValueError('Frozen labels do not match source episodes')
    if cfg['kind']=='joint_absolute':return dataset
    updated=source.remove_columns('action').add_column('action',a['tcp'][offsets].tolist())
    updated=updated.cast_column('action',Sequence(Value('float32'),length=7))
    updated.set_transform(hf_transform_to_torch)
    dataset.hf_dataset=updated
    dataset.meta.info=deepcopy(dataset.meta.info)
    dataset.meta.info['features']['action'].update(names=TCP_NAMES,shape=[7])
    return dataset


def transformed_stats(cfg,episodes):
    a=_labels(cfg);mask=np.isin(a['episode_index'],episodes)
    if set(a['episode_index'][mask].tolist())!=set(episodes):raise ValueError('Missing train labels')
    return numeric_stats(a['tcp' if cfg['kind']=='tcp_absolute' else 'joint'][mask])


def task_space_metrics(pred,target,valid,kind,model):
    """Pre-IK error to expert targets, not error to object or autonomous success."""
    from scipy.spatial.transform import Rotation
    pred,target=np.asarray(pred,dtype=float),np.asarray(target,dtype=float)
    valid=np.asarray(valid,dtype=bool)
    dim=6 if kind=='joint_absolute' else 7
    if kind not in ('joint_absolute','tcp_absolute') or pred.shape!=target.shape or pred.shape[:-1]!=valid.shape or pred.shape[-1]!=dim:
        raise ValueError('Task-space metric shapes or representation invalid')
    p,t=pred[valid],target[valid]
    if not len(p) or not np.isfinite(p).all() or not np.isfinite(t).all():raise ValueError('No valid finite targets')
    if kind=='joint_absolute':
        P,T=model.tcp(p),model.tcp(t)
        dp=P[:,:3,3]-T[:,:3,3];rp,rt=P[:,:3,:3],T[:,:3,:3]
    else:
        dp=p[:,:3]-t[:,:3]
        rp=Rotation.from_rotvec(p[:,3:6]).as_matrix();rt=Rotation.from_rotvec(t[:,3:6]).as_matrix()
    angle=Rotation.from_matrix(np.swapaxes(rt,-1,-2)@rp).magnitude()
    bias=dp.mean(0);xy=np.linalg.norm(dp[:,:2],axis=1)
    return {'valid_targets':len(p),'reference':'expert commanded fixed TCP; robot base frame; BEFORE IK',
        'bias_xyz_m':bias.tolist(),'xy_rmse_m':float(np.sqrt(np.mean(xy**2))),
        'xy_median_m':float(np.median(xy)),'xy_p95_m':float(np.quantile(xy,.95)),
        'xy_mse_m2':float(np.mean(xy**2)), 'xy_bias_squared_m2':float(bias[:2]@bias[:2]),
        'xy_variance_m2':float(np.mean(np.sum((dp[:,:2]-bias[:2])**2,axis=1))),
        'xyz_rmse_m':float(np.sqrt(np.mean(np.sum(dp**2,axis=1)))),
        'orientation_rmse_rad':float(np.sqrt(np.mean(angle**2))),
        'orientation_p95_rad':float(np.quantile(angle,.95))}


def load_frozen_protocol(path, expected_sha256):
    try:
        if digest(path)!=expected_sha256:raise ValueError('Frozen protocol hash changed')
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('Missing or invalid frozen protocol: '+str(path)) from exc


def pair_input_snapshot(spec):
    """Content-bound comparison inputs, including RGB and model configuration."""
    from .data import file_inventory
    checkpoint=Path(spec['policy']['path'])
    return {'dataset':deepcopy(spec['dataset']), 'validation':deepcopy(spec['validation']),
        'training':deepcopy(spec['training']), 'normalization':spec['normalization'],
        'split_sha256':digest(spec['split_manifest']),
        'source_contract_sha256':digest(spec['action_space']['source_contract']),
        'dataset_inventory':file_inventory(spec['dataset']['root']),
        'initial_checkpoint_files':{p.name:digest(p) for p in sorted(checkpoint.iterdir()) if p.is_file()}}


def validate_pair_protocol(spec,split):
    cfg=spec['action_space']
    protocol=load_frozen_protocol(cfg['protocol'],cfg['protocol_sha256'])
    required_protocol={'schema_version','status','train','validation','batch_size','seed','steps','H','K','labels_sha256','urdf_sha256','policy','source_root','source_parquet_hashes','initial_weights_sha256','frozen_inputs','contracts_sha256'}
    if not isinstance(protocol,dict) or not required_protocol.issubset(protocol) or protocol.get('schema_version')!=2:
        raise ValueError('Frozen paired inputs missing; prepare protocol schema_version=2')
    if protocol['status']!='FROZEN' or protocol['H']!=50 or protocol['K']!=20:
        raise ValueError('Paired protocol requires FROZEN H=50 K=20')
    for key in ('train','validation'):
        if split[key]!=protocol[key]:raise ValueError('Frozen '+key+' selection changed')
    for key in ('batch_size','seed','steps'):
        if key=='steps' and spec['experiment'].get('smoke') and 0<spec['training']['steps']<=2:continue
        if spec['training'][key]!=protocol[key]:raise ValueError('Frozen '+key+' changed')
    if spec['policy']['n_action_steps']!=protocol['K']:raise ValueError('Frozen K changed')
    for key in ('labels_sha256','urdf_sha256'):
        if cfg[key]!=protocol[key]:raise ValueError('Frozen '+key+' changed')
    if spec['policy']!=protocol['policy']:raise ValueError('Frozen policy/scheduler changed')
    frozen=protocol['frozen_inputs']
    required={'dataset','validation','training','normalization','split_sha256','source_contract_sha256','dataset_inventory','initial_checkpoint_files'}
    if set(frozen)!=required:raise ValueError('Frozen input schema incomplete or unknown')
    for key in ('dataset','validation','normalization'):
        if spec[key]!=frozen[key]:raise ValueError('Frozen '+key+' changed')
    if spec['dataset']['root']!=protocol['source_root']:raise ValueError('Frozen source_root changed')
    try:
        if digest(spec['contract'])!=protocol['contracts_sha256'][cfg['kind']]:
            raise ValueError('Frozen effective contract changed')
        current=pair_input_snapshot(spec)
    except (OSError,KeyError) as exc:
        raise ValueError('Frozen input is missing: '+str(exc)) from exc
    if spec['experiment'].get('smoke') and 0<spec['training']['steps']<=2:
        # A technical smoke is explicitly ineligible for scientific comparison.
        for key in ('steps','save_freq','log_freq'):
            if key in frozen['training']:current['training'][key]=frozen['training'][key]
    for key,value in frozen.items():
        if key not in current or current[key]!=value:raise ValueError('Frozen '+key+' changed')
    if current['initial_checkpoint_files'].get('model.safetensors')!=protocol['initial_weights_sha256']:
        raise ValueError('Frozen initial weights changed')
    parquet={str(Path(spec['dataset']['root'])/p):entry['sha256']
        for p,entry in current['dataset_inventory'].items() if p.startswith('data/') and p.endswith('.parquet')}
    if parquet!=protocol['source_parquet_hashes']:raise ValueError('Frozen source parquet hashes changed')
