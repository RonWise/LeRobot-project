"""Prevent a fixed-scene bridge from silently ignoring case-specific plate/base geometry."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import yaml


def geometry_signature(config,key):
    section=yaml.safe_load(Path(config).read_text())['local'][key]
    return section_signature(section)


def section_signature(section, *, per_env_plate=False):
    simulation=deepcopy(section['simulation'])
    cube=simulation['object_placements']['blue_cube']
    # Only XY and yaw are overridden by env.reset(cases=...). Z/scale/material stay fixed.
    if 'position' in cube:cube['position']=cube['position'][2:]
    if 'orientation' in cube:
        q=cube['orientation']
        if abs(q[1])+abs(q[2])>1e-8:raise ValueError('Case cube tilt is not supported by reset')
        cube.pop('orientation')
    state=dict(section,simulation=simulation)
    if per_env_plate:
        # Only the batched viewer installs per-environment plate transforms.
        # Bridge signatures must keep the original fixed target and release point.
        plate = simulation['object_placements']['red_plate']
        if (simulation.get('placement_mode') != 'fixed' or plate.get('body_type') != 'kinematic'
                or simulation.get('target_object_id') != 'red_plate'
                or section.get('task_type', 'pick_and_place') != 'pick_and_place'):
            raise ValueError('Batched plate placement requires a fixed layout with a kinematic red plate')
        pos, q = plate['position'], plate['orientation']
        if (len(pos) != 3 or len(q) != 4 or not all(math.isfinite(x) for x in (*pos, *q))
                or abs(q[1])+abs(q[2]) > 1e-8 or abs(math.hypot(q[0], q[3])-1) > 1e-5
                or 'position_per_env' in plate or 'orientation_per_env' in plate):
            raise ValueError('Each plate requires one finite XY position and a unit yaw quaternion')
        plate['position'] = pos[2:]
        plate.pop('orientation')
        # The release waypoint belongs to the expert, never to the success region.
        state.pop('release_offset_xy_m', None)
    return hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()


def validate_case_geometry(config,key,cases):
    referenced=[c for c in cases if c.get('runtime_config_path')]
    if not referenced:return None
    if not config or not key:raise ValueError('Case runtime config requires an explicit bridge scene config')
    signature=geometry_signature(config,key)
    for case in referenced:
        if geometry_signature(case['runtime_config_path'],key)!=signature:
            raise ValueError('Case geometry differs from active bridge. Start a bridge for this runtime config/geometry group.')
    return signature
