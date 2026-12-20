from pathlib import Path
from dataclasses import dataclass
import json,math
ROOT=Path(__file__).resolve().parents[4]
HORIZON=600
PLATE_HORIZON=HORIZON+240  # One extra bounded RETURN_HOME stage.
INSTRUCTION='Pick up the blue cube and place it on the red plate.'
@dataclass(frozen=True)
class TaskGeometry:
    task_type: str='pick_and_place'
    target_present: bool=True
    pick_hold_steps: int=20
    @property
    def grasp_lookahead_stages(self):
        return ('DESCEND','LIFT') if self.task_type=='pick_up' else ('DESCEND','LIFT','TRANSPORT','PLACE_DESCEND','RETREAT_UP')
    tray_x: float=.235
    tray_y: float=.075
    inner_half: float=.055
    wall: float=.003
    floor: float=.004
    height: float=.018
    cube_half: float=.015
    # Full collision bbox for evaluation/reset; old archived geometries retain
    # the scalar cube_half fallback. The planner keeps a conservative cube bound.
    cube_half_extents: tuple=()
    manip_object_id: str=''
    target_object_id: str=''
    target_kind: str='surface'
    target_outer_half: tuple=()
    kind: str='tray'
    table_z: float=0.
    table_depth: float=.05
    table_bounds: tuple=(-.45,-.35,.45,.35)
    target_yaw: float=0.
    target_half: tuple=(.055,.055)
    spawn_xy: tuple=(.24,-.065)
    spawn_yaw: float=0.
    ik_seed_qpos: tuple=()
    grasp_yaw_offset: float=0.
    grasp_search: bool=False
    grasp_tilt_candidates_deg: tuple=()  # Empty preserves historical top approach.
    grasp_tilt_tolerance_deg: float=7.5
    carry_orientation_limit_deg: float=2.
    approach_orientation_limit_deg: float=2.  # Jaw-axis freedom above cube; final grasp remains 2deg.
    transport_yaw_candidates_deg: tuple=(0.,-45.,45.,-90.,90.,-135.,135.,180.)
    # Waypoint offsets along world Z from the initial cube centre.
    # Keep historical defaults for archived configs without explicit settings.
    initial_lift_m: float=.07  # World-Z rise from the measured home TCP.
    pregrasp_height_m: float=.04
    lift_height_m: float=.05
    retreat_lift_m: float=.02
    motion_stage_timeout_s: float=12.
    episode_timeout_s: float=PLATE_HORIZON/20
    joint_limits_rad: tuple=()  # Optional tighter planning ranges in SO101 joint order.
    release_offset: tuple=(0.,0.)
    @property
    def release_x(self):
        return self.tray_x+self.release_offset[0]
    @property
    def release_y(self):
        return self.tray_y+self.release_offset[1]
    @property
    def episode_horizon(self):
        return math.ceil(self.episode_timeout_s*20) if self.kind=='plate' else HORIZON
    @property
    def boxes(self):
        if not self.target_present:return []
        if self.kind=='plate':
            if self.target_kind=='container':
                x,y=self.target_half;ox,oy=self.target_outer_half
                wx,wy=ox-x,oy-y;z=self.height
                return [([0,0,self.floor/2],[ox,oy,self.floor/2]),
                    ([x+wx/2,0,z/2],[wx/2,oy,z/2]),([-x-wx/2,0,z/2],[wx/2,oy,z/2]),
                    ([0,y+wy/2,z/2],[x,wy/2,z/2]),([0,-y-wy/2,z/2],[x,wy/2,z/2])]
            return [([0,0,self.floor/2],[*self.target_half,self.floor/2])]
        h,w,f,z=self.inner_half,self.wall,self.floor,self.height
        return [([0,0,f/2],[h+w,h+w,f/2]),([h+w/2,0,z/2],[w/2,h+w,z/2]),
                ([-h-w/2,0,z/2],[w/2,h+w,z/2]),([0,h+w/2,z/2],[h,w/2,z/2]),([0,-h-w/2,z/2],[h,w/2,z/2])]
GEOMETRY=TaskGeometry()


def selected_task_objects(cfg,task_type='pick_and_place'):
    """Resolve explicit task IDs, including the scene loader's object filters."""
    objects=cfg.get('object_placements',{})
    ids=[]
    fields=('manip_object_id',) if task_type=='pick_up' and cfg.get('target_object_id') is None else ('manip_object_id','target_object_id')
    for field in fields:
        value=cfg.get(field)
        if value is None or str(value) not in objects:
            raise ValueError(f'{field}={value!r} must identify an object in object_placements')
        ids.append(str(value))
    if len(ids)==2 and ids[0]==ids[1]:
        raise ValueError('manip_object_id and target_object_id must be different objects')
    include=cfg.get('include_objects')
    exclude=cfg.get('exclude_objects') or []
    if include is not None:
        allowed={ids[0]} if include=='manip_only' else {str(x) for x in include}
        if not set(ids)<=allowed:
            raise ValueError('include_objects must include both manip_object_id and target_object_id')
    elif set(ids)&{str(x) for x in exclude}:
        raise ValueError('exclude_objects must not exclude manip_object_id or target_object_id')
    return ids[0],ids[1] if len(ids)==2 else None


def scene_task(key,config='configs/scenes/s569.yaml'):
    """Build task geometry from the configured collision meshes and their scale.

    Historical qualification measurements are documentation, not size limits.
    Planning and evaluation must use the same dimensions as simulated contacts.
    """
    import copy, math
    import numpy as np
    import trimesh
    import yaml
    section=yaml.safe_load((ROOT/config).read_text())['local'][key]
    from openreal2sim.simulation.so101_wrist import configure_wrist
    cfg=copy.deepcopy(section['simulation'])
    configure_wrist(cfg)
    task_type=section.get('task_type','pick_and_place')
    if task_type not in ('pick_and_place','pick_up'):raise ValueError('Unsupported SO101 task type')
    source_id,target_id=selected_task_objects(cfg,task_type)
    cfg['scene_json_path']=str(ROOT/cfg['scene_json_path'])
    for obj in cfg['object_placements'].values():
        for field in ('mesh_path','collision_mesh_path'):
            obj[field]=str(ROOT/obj[field])
    scene=json.loads(Path(cfg['scene_json_path']).read_text())
    table=trimesh.load(Path(cfg['scene_json_path']).parent/cfg['bg_collision_mesh'],force='mesh')
    if 'transform' in scene.get('background', {}):
        from openreal2sim.learning.so101.lab_toolkit.calibration import rigid
        table.apply_transform(rigid(scene['background']['transform']))
    low,high=table.bounds
    cube=cfg['object_placements'][source_id]
    plate=cfg['object_placements'][target_id] if target_id is not None else dict(position=[0.,0.,0.],orientation=[1.,0.,0.,0.])
    # Match the scene loader: physical dimensions are local mesh bounds times
    # the uniform object scale. Do not gate configurable sizes against old
    # qualification metadata or keep evaluating a resized object as a 40mm cube.
    size={'plate':[0.,0.,0.]}
    for name,obj in [('cube',cube)]+([('plate',plate)] if target_id is not None else []):
        mesh=trimesh.load(obj['collision_mesh_path'],force='mesh')
        dimensions=np.asarray(mesh.extents,dtype=float)*float(obj.get('scale',1.))
        if dimensions.shape!=(3,) or not np.isfinite(dimensions).all() or (dimensions<=0).any():
            raise ValueError(f'{name} collision dimensions must be finite and positive')
        size[name]=dimensions.tolist()

    region=plate.get('task_region',{})
    if not isinstance(region,dict) or region.get('kind','surface') not in ('surface','container'):
        raise ValueError('target task_region.kind must be surface or container')
    target_kind=region.get('kind','surface')
    floor=size['plate'][2]
    outer_half=np.array(size['plate'][:2])/2
    target_half=outer_half.copy()
    if target_kind=='container':
        scale=float(plate.get('scale',1.))
        try:
            target_half=np.asarray(region['inner_half'],dtype=float)*scale
            floor=float(region['floor_height'])*scale
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError('container task_region requires inner_half and floor_height in unscaled mesh units') from error
        if (target_half.shape!=(2,) or not np.isfinite(target_half).all() or
            (target_half<=0).any() or (target_half>=outer_half).any() or
            not math.isfinite(floor) or not 0<floor<size['plate'][2]):
            raise ValueError('container task_region must lie inside the collision mesh bounds')

    yaw=lambda obj: 2*math.atan2(obj['orientation'][3],obj['orientation'][0])
    # Move only the release point. Collisions and success still use the observed plate.
    offset=np.asarray(section.get('release_offset_xy_m',[0.,0.]),dtype=float)
    if offset.shape!=(2,) or not np.isfinite(offset).all():
        raise ValueError('Invalid release offset')
    if np.any(offset):
        safe_radius=min(target_half)-np.linalg.norm(size['cube'][:2])/2-.010
        if task_type!='pick_and_place' or target_kind!='surface' or np.linalg.norm(offset)>safe_radius:
            raise ValueError('Release point must leave 10 mm of clearance for every cube orientation')
    g=TaskGeometry(release_offset=tuple(offset.tolist()),kind='plate',task_type=task_type,target_present=target_id is not None,manip_object_id=source_id,target_object_id=target_id or '',
        tray_x=plate['position'][0],tray_y=plate['position'][1],
        table_z=float(high[2]),table_depth=float(high[2]-low[2]),
        table_bounds=tuple([*low[:2],*high[:2]]),floor=floor,
        target_kind=target_kind,target_outer_half=tuple(outer_half),
        height=size['plate'][2] if target_kind=='container' else .018,
        target_half=tuple(target_half),target_yaw=yaw(plate),
        cube_half=max(size['cube'])/2,cube_half_extents=tuple(v/2 for v in size['cube']),
        spawn_xy=tuple(cube['position']),spawn_yaw=yaw(cube),
        ik_seed_qpos=tuple(section.get('expert',{}).get('ik_seed_qpos',())),
        grasp_yaw_offset=section.get('expert',{}).get('grasp_yaw_offset_rad',0.),
        grasp_search=section.get('expert',{}).get('grasp_search',False),
        grasp_tilt_candidates_deg=tuple(section.get('expert',{}).get('grasp_tilt_candidates_deg',())),
        grasp_tilt_tolerance_deg=section.get('expert',{}).get('grasp_tilt_tolerance_deg',7.5),
        carry_orientation_limit_deg=section.get('expert',{}).get('carry_orientation_limit_deg',2.),
        approach_orientation_limit_deg=section.get('expert',{}).get('approach_orientation_limit_deg',2.),
        transport_yaw_candidates_deg=tuple(section.get('expert',{}).get('transport_yaw_candidates_deg',(0.,-45.,45.,-90.,90.,-135.,135.,180.))),
        initial_lift_m=section.get('expert',{}).get('initial_lift_m',.07),
        pregrasp_height_m=section.get('expert',{}).get('pregrasp_height_m',.04),
        lift_height_m=section.get('expert',{}).get('lift_height_m',.05),
        retreat_lift_m=section.get('expert',{}).get('retreat_lift_m',.02),
        motion_stage_timeout_s=section.get('expert',{}).get('motion_stage_timeout_s',12.),
        joint_limits_rad=tuple(tuple(row) for row in section.get('expert',{}).get('joint_limits_rad',())),
        episode_timeout_s=section.get('expert',{}).get('episode_timeout_s',PLATE_HORIZON/20))
    if 'joint_limits_rad' in section.get('expert',{}):
        limits=np.asarray(g.joint_limits_rad,dtype=float)
        if limits.shape!=(6,2) or not np.isfinite(limits).all() or np.any(limits[:,0]>=limits[:,1]):
            raise ValueError('expert.joint_limits_rad must contain six finite ordered intervals')
        home=np.asarray(cfg['robot_init_qpos'],dtype=float)
        if home.shape!=(6,) or not np.isfinite(home).all() or np.any((home<limits[:,0])|(home>limits[:,1])):
            raise ValueError('Initial pose outside planning limits')
        if not limits[5,0] < .6 <= limits[5,1]:
            raise ValueError('The expert opening target is outside the gripper range')
    for field in ('initial_lift_m','pregrasp_height_m','lift_height_m','retreat_lift_m','motion_stage_timeout_s','episode_timeout_s'):
        value=getattr(g,field)
        if not math.isfinite(value) or value<=0:raise ValueError(field+' must be finite and positive')
    if not math.isfinite(g.approach_orientation_limit_deg) or not 2<=g.approach_orientation_limit_deg<=20:
        raise ValueError('approach_orientation_limit_deg must be between 2 and 20')
    if not g.transport_yaw_candidates_deg or len(g.transport_yaw_candidates_deg)>8 or any(not math.isfinite(a) or abs(a)>180 for a in g.transport_yaw_candidates_deg):
        raise ValueError('transport_yaw_candidates_deg requires 1..8 finite angles within +/-180 deg')
    if len(g.grasp_tilt_candidates_deg)>13 or any(not math.isfinite(a) or not 0<=a<=90 for a in g.grasp_tilt_candidates_deg):
        raise ValueError('grasp_tilt_candidates_deg requires finite angles within 0..90 deg, at most 13')
    if len(set(g.grasp_tilt_candidates_deg))!=len(g.grasp_tilt_candidates_deg):
        raise ValueError('grasp_tilt_candidates_deg must be unique')
    if not math.isfinite(g.grasp_tilt_tolerance_deg) or not 0<g.grasp_tilt_tolerance_deg<=15:
        raise ValueError('grasp_tilt_tolerance_deg must be in (0,15]')
    if g.grasp_tilt_candidates_deg and not g.grasp_search:
        raise ValueError('grasp_tilt_candidates_deg requires grasp_search')
    if not isinstance(g.grasp_search,bool):raise ValueError('grasp_search must be boolean')
    if not math.isfinite(g.carry_orientation_limit_deg) or not 2<=g.carry_orientation_limit_deg<=20:
        raise ValueError('carry_orientation_limit_deg must be between 2 and 20')
    if not np.isclose(g.table_z,scene['groundplane_in_sim']['point'][2],atol=1e-6):raise ValueError('Table top disagrees with scene ground plane')
    return cfg,g
