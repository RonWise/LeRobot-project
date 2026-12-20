"""Check the evidence of a converted REAL dataset."""
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..contract import JOINTS
from ..embodiment import JointMapping
from .evidence import digest

SOURCE_KIND = "nominal_real_conversion_v1"


def convert_vectors(values,mapping,names):
    if list(names)!=[n+'.pos' for n in JOINTS]:raise ValueError('Native joint order must be explicit')
    x=np.asarray(values,dtype=np.float64)
    mapping._values(x)
    if np.any((x[...,5]<0)|(x[...,5]>100)):raise ValueError('Native gripper outside [0,100]')
    return mapping.to_urdf(x).astype(np.float32)


def read_tables(root,category):
    return pa.concat_tables([pq.read_table(p) for p in sorted((Path(root)/category).rglob('*.parquet'))])


def verify_conversion(root,source):
    """Bind proof to a frozen profile, raw labels and the published tables."""
    root=Path(root);side=root.with_name(root.name+'.diagnostics')
    proof=source['conversion']
    required={'coordinate_profile.json','follower_calibration.json','episodes.csv','native_vectors.npz','source_inventory.json','conversion_audit.json'}
    if set(proof['files']) != required:raise ValueError('Incomplete real conversion evidence')
    for name,sha in proof['files'].items():
        p=(side/name).resolve()
        if side.resolve() not in p.parents or not p.is_file() or digest(p)!=sha:
            raise ValueError('Real conversion evidence hash mismatch: '+name)
    mapping=JointMapping.load(side/'coordinate_profile.json')
    if mapping.profile_id!=proof['profile_id'] or proof['mechanical_qualification']!='PROVISIONAL':
        raise ValueError('Invalid real conversion profile/status')
    if json.loads((side/'follower_calibration.json').read_text())!=mapping.profile['follower_calibration']:
        raise ValueError('Conversion calibration disagrees with profile')
    table=read_tables(root,'data')
    with np.load(side/'native_vectors.npz',allow_pickle=False) as raw:
        for k in ('index','episode_index','frame_index','timestamp'):
            np.testing.assert_array_equal(np.asarray(table[k]),raw[k])
        for key in ('action','observation.state'):
            expected=convert_vectors(raw[key],mapping,[n+'.pos' for n in JOINTS])
            np.testing.assert_array_equal(np.asarray(table[key].to_pylist(),np.float32),expected)
    return dict(source_kind=SOURCE_KIND,coordinate_conversion_verified=True,
                mechanical_qualification='PROVISIONAL',hardware_deployment_qualified=False,
                profile_id=mapping.profile_id,labels='recorded requested absolute commands; no future-state substitution')
