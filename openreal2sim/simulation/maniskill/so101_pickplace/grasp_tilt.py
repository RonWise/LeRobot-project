"""Bounded tilt-family candidates and collision-checked oblique approaches.

Tilt is continuous inside each configured angular interval; jaw-face alignment
and position remain independent acceptance conditions. 0deg is downward,
90deg horizontal. This module is opt-in; archived configurations are unchanged.
"""
import copy
import time
import numpy as np
import sapien
from scipy.optimize import least_squares
from transforms3d.quaternions import quat2mat
from ..planner_core.stage_result import StageResult


def solve_endpoint(model,point,yaw,tilt,gripper,current,tilt_tolerance_deg=None):
    pl=model.planner;limits=np.asarray(pl.joint_limits)[:5]
    lo,hi=limits[:,0]+.001,limits[:,1]-.001
    base_R=quat2mat(model.base_pose.q.astype(float));base_p=model.base_pose.p.astype(float)
    offset=model.body_tcp.p.astype(float);point=np.asarray(point,dtype=float)
    axis=np.array([np.cos(yaw),np.sin(yaw),0.]);side=np.array([-np.sin(yaw),np.cos(yaw),0.])
    tolerance=model.geometry.grasp_tilt_tolerance_deg if tilt_tolerance_deg is None else tilt_tolerance_deg
    amin,amax=np.deg2rad([max(0.,tilt-tolerance),min(90.,tilt+tolerance)])
    def errors(x):
        pl.pinocchio_model.compute_forward_kinematics(np.r_[x,gripper])
        v=pl.pinocchio_model.get_link_pose(pl.move_group_link_id)
        R=base_R@quat2mat(v[3:]);xyz=base_p+base_R@v[:3]+R@offset
        angle=np.arctan2(-side@R[:,2],R[2,2])
        return xyz-point,R[:,0]-axis,angle,R
    def residual(x):
        p,a,t,R=errors(x)
        return np.r_[p/.001,a/(2*np.sin(np.deg2rad(2)/2)),max(0.,amin+1e-5-t)/.005,max(0.,t-amax+1e-5)/.005]
    seeds=[np.asarray(current)[:5],np.zeros(5)]
    if model.geometry.ik_seed_qpos:seeds.insert(1,np.asarray(model.geometry.ik_seed_qpos)[:5])
    for roll in (-2.,2.):
        seed=seeds[0].copy();seed[4]=roll;seeds.append(seed)
    best=None
    for seed in seeds:
        fit=least_squares(residual,np.clip(seed,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        dp,da,t,R=errors(fit.x);q=np.r_[fit.x,gripper]
        pos=float(np.linalg.norm(dp));axis_error=float(np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm(da)/2,0,1))))
        diag=dict(position_error_m=pos,axis_error_deg=axis_error,tilt_deg=float(np.rad2deg(t)),
                  requested_tilt_deg=float(tilt),tilt_interval_deg=np.rad2deg([amin,amax]).tolist(),
                  score=float(np.linalg.norm(residual(fit.x))),validation_samples=0,collisions=[])
        if best is None or diag['score']<best['score']:best=diag
        if pos<=.001 and axis_error<=2 and amin-1e-7<=t<=amax+1e-7 and R[2,2]>=-1e-7:
            checked,bad=model.validate(q[None,:],gripper)
            diag.update(validation_samples=checked,collisions=bad)
            if not bad:return q,diag
    return None,best


def linear_metrics(model,positions,gripper,start,target):
    origin=(start*model.body_tcp).p.astype(float);goal=(target*model.body_tcp).p.astype(float)
    delta=goal-origin;length=float(np.linalg.norm(delta));direction=delta/max(length,1e-12)
    desired=target.to_transformation_matrix()[:3,:3];points=[];axes=[];angles=[];down=[]
    full=np.column_stack([np.asarray(positions)[:,:5],np.full(len(positions),gripper)])
    for i,end in enumerate(full):
        previous=full[max(0,i-1)];count=max(1,int(np.ceil(np.max(abs(end-previous))/.01)))
        for q in np.linspace(previous,end,count+1):
            pose=model.world_link_pose(q);R=pose.to_transformation_matrix()[:3,:3]
            points.append((pose*model.body_tcp).p.astype(float))
            axes.append(float(np.arccos(np.clip(R[:,0]@desired[:,0],-1,1))))
            angles.append(float(np.arccos(np.clip((np.trace(desired.T@R)-1)/2,-1,1))))
            down.append(float(R[2,2]))
    points=np.asarray(points);progress=(points-origin)@direction
    cross=np.linalg.norm(points-origin-progress[:,None]*direction,axis=1)
    endpoint=float(np.linalg.norm(points[-1]-goal))
    alignment=float(np.dot(-direction,desired[:,2]))
    backtrack=float(max(0.,-np.diff(progress).min())) if len(progress)>1 else 0.
    metrics=dict(directional_approach=True,samples=len(points),max_line_drift_m=float(cross.max()),
        final_position_error_m=endpoint,max_backtrack_m=backtrack,approach_axis_cos=alignment,
        final_orientation_error_rad=angles[-1],final_axis_error_rad=axes[-1],max_axis_error_rad=max(axes),max_orientation_error_rad=max(angles),min_down_cos=min(down))
    metrics['accepted']=bool(length>1e-6 and cross.max()<=.002 and endpoint<=.001 and backtrack<=.0005
        and progress.min()>=-.001 and progress.max()<=length+.001 and alignment>=np.cos(np.deg2rad(5))
        and angles[-1]<=np.deg2rad(2)+1e-6 and axes[-1]<=np.deg2rad(2)+1e-6 and max(axes)<=np.deg2rad(max(2,model.geometry.approach_orientation_limit_deg))+1e-6
        and max(angles)<=np.deg2rad(model.geometry.grasp_tilt_tolerance_deg+2)+1e-6 and min(down)>=-1e-6)
    return metrics


def cube_path_collisions(model,positions,gripper,cube,allow_jaws):
    """Independent target-cube check; only the two contacting jaw links may touch."""
    obj=model.fcl.CollisionObject(model.fcl.Box(*([2*model.geometry.cube_half]*3)),cube.p,cube.q)
    robot=model.planner.robot;fcl_model=robot.get_fcl_model();request=model.fcl.CollisionRequest()
    count=0
    full=np.column_stack([np.asarray(positions)[:,:5],np.full(len(positions),gripper)])
    for i,end in enumerate(full):
        previous=full[max(0,i-1)];steps=max(1,int(np.ceil(np.max(abs(end-previous))/.01)))
        for q in np.linspace(previous,end,steps+1):
            count+=1;robot.set_qpos(q,True)
            for name,link in zip(fcl_model.get_collision_link_names(),fcl_model.get_collision_objects()):
                if allow_jaws and name in ('gripper_link','moving_jaw_so101_v1_link'):continue
                if model.fcl.collide(obj,link,request).is_collision():return count,[['source_cube','robot','source_cube',name]]
    return count,[]


def checked_result(model,native,stage,gripper,target,started,metrics=None,cube=None,allow_jaws=False):
    raw=native['status'];checked=0;bad=[];full=None;resolved=None
    if raw=='Success':
        full=np.column_stack([np.asarray(native['position'])[:,:5],np.full(len(native['position']),gripper)])
        limits=np.asarray(model.planner.joint_limits)
        if not np.isfinite(full).all() or (full<limits[:,0]-1e-6).any() or (full>limits[:,1]+1e-6).any():raw='JointLimitValidationFailed'
        elif metrics is not None and not metrics['accepted']:raw='ApproachValidationFailed'
        else:
            checked,bad=model.validate(full,gripper)
            if not bad and cube is not None:
                count,bad=cube_path_collisions(model,full,gripper,cube,allow_jaws);checked+=count
            pose=model.world_link_pose(full[-1]);resolved=np.r_[pose.p,pose.q].tolist()
    ok=raw=='Success' and not bad
    diag=dict(slot=model.slot,planning_s=time.perf_counter()-started,validation_samples=checked,collisions=bad,
        current_qpos=model.qpos().tolist(),requested_target_pose=np.r_[target.p,target.q].tolist(),
        target_pose=np.r_[target.p,target.q].tolist(),resolved_goal_pose=resolved,
        cartesian_segment=metrics is not None,cartesian_validation=metrics,attached_cube=False,
        attached_fcl_validation=False,point_cloud=False,initial_support_pair=False,
        planning_method='MPlib.RRTConnect_directional_approach_TOPP' if stage=='DESCEND' else 'MPlib.RRTConnect')
    result=StageResult(stage_name=stage,success=ok,planner_status=raw,execution_status='queued' if ok else 'rejected',controller_diag=diag)
    if not ok:return None,result
    return np.vstack([full,np.repeat(full[-1:],6,axis=0)]).astype('float32'),result


def approach(model,target,gripper):
    started=time.perf_counter();model.sync_attachment(False)
    limits=np.asarray(model.planner.joint_limits);measured=model.qpos();current=np.clip(measured,limits[:,0]+1e-6,limits[:,1]-1e-6)
    start=model.world_link_pose(current);origin=(start*model.body_tcp).p;goal=(target*model.body_tcp).p
    R=target.to_transformation_matrix()[:3,:3];yaw=float(np.arctan2(R[1,0],R[0,0]))
    side=np.array([-np.sin(yaw),np.cos(yaw),0.]);tilt=float(np.rad2deg(np.arctan2(-side@R[:,2],R[2,2])))
    native={'status':'StartStateOutOfLimits'};waypoints=[];path=[current[:5]]
    if np.max(abs(current-measured))<=.002:
        native={'status':'Success'}
        count=max(2,int(np.ceil(np.linalg.norm(goal-origin)/.004)))
        for fraction in np.linspace(0,1,count+1)[1:]:
            point=origin+fraction*(goal-origin)
            q,diag=solve_endpoint(model,point,yaw,tilt,gripper,current,tilt_tolerance_deg=1.5)
            waypoints.append(dict(fraction=float(fraction),solution=diag))
            if q is None:native={'status':'ApproachWaypointIKFailed'};break
            segment=model.planner.plan_qpos_to_qpos([q],current,time_step=model.base_env.control_timestep,
                planning_time=.2,use_attach=False,use_point_cloud=False)
            if segment['status']!='Success':native=segment;break
            path.extend(np.asarray(segment['position'])[1:,:5]);current=q
        if native['status']=='Success':
            path=np.asarray(path);path=path[np.r_[True,np.max(abs(np.diff(path,axis=0)),axis=1)>1e-8]]
            if len(path)<2:native={'status':'EmptyApproach'}
            else:
                _,positions,_,_,_=model.planner.TOPP(path,model.base_env.control_timestep)
                native=dict(status='Success',position=positions)
    metrics=linear_metrics(model,native['position'],gripper,start,target) if native['status']=='Success' else None
    cube=model.world_link_pose(measured)*model.object_relative()
    path,result=checked_result(model,native,'DESCEND',gripper,target,started,metrics,cube,True)
    result.controller_diag['approach_waypoints']=waypoints
    model.last_result=result
    return path,result


def candidate(model,target,gripper,yaw,tilt):
    started=time.perf_counter();g=model.geometry;model.sync_attachment(False)
    initial=model.qpos();cube=model.world_link_pose(initial)*model.object_relative();source=cube.p.astype(float)
    endpoint,endpoint_diag=solve_endpoint(model,source,yaw,tilt,.6,initial)
    if endpoint is None:
        path,result=checked_result(model,{'status':'TiltGraspIKFailed'},'PREGRASP',gripper,target,started)
        result.controller_diag['tilt_endpoint']=endpoint_diag
        return path,result
    grasp=model.world_link_pose(endpoint);R=grasp.to_transformation_matrix()[:3,:3]
    actual_tilt=endpoint_diag['tilt_deg'];above=(grasp*model.body_tcp).p+R[:,2]*g.pregrasp_height_m
    pregrasp=sapien.Pose(above-R@model.body_tcp.p,grasp.q)
    q,pre_diag=solve_endpoint(model,above,yaw,actual_tilt,gripper,initial,tilt_tolerance_deg=1.5)
    if q is None:
        path,result=checked_result(model,{'status':'TiltPregraspIKFailed'},'PREGRASP',gripper,pregrasp,started)
        result.controller_diag.update(tilt_endpoint=endpoint_diag,tilt_pregrasp=pre_diag)
        return path,result
    world=model.planner.planning_world
    world.set_normal_object('grasp_source_cube',model.fcl.CollisionObject(model.fcl.Box(*([2*g.cube_half]*3)),cube.p,cube.q))
    try:
        native=model.planner.plan_qpos_to_qpos([q],initial,time_step=model.base_env.control_timestep,
            use_attach=False,use_point_cloud=False)
        path,result=checked_result(model,native,'PREGRASP',gripper,pregrasp,started)
        if path is not None:
            # OPEN_PREGRASP must have clearance as well as the closed-arm transit.
            _,bad=model.validate(q[None,:],.6)
            if bad:
                path=None;result.success=False;result.execution_status='rejected';result.planner_status='TiltOpenPregraspCollision'
                result.controller_diag['collisions']=bad
    finally:world.remove_normal_object('grasp_source_cube')
    result.controller_diag.update(tilt_endpoint=endpoint_diag,tilt_pregrasp=pre_diag)
    if path is None:return path,result
    original=copy.deepcopy(result);q=path[-1].copy();q[5]=.6
    relative=model.world_link_pose(q).inv()*cube
    delta=np.arctan2(g.release_y-model.base_pose.p[1],g.release_x-model.base_pose.p[0])-np.arctan2(source[1]-model.base_pose.p[1],source[0]-model.base_pose.p[0])
    lookahead=[]
    for stage in g.grasp_lookahead_stages:
        with model.predicted_state(q,relative):
            if stage=='DESCEND':predicted,check=approach(model,grasp,.6)
            else:
                if stage=='LIFT':goal=model.tcp_target(source+[0,0,g.lift_height_m],yaw)
                elif stage=='TRANSPORT':goal=model.carried_target([g.release_x,g.release_y,source[2]+g.lift_height_m],yaw+delta)
                elif stage=='PLACE_DESCEND':goal=model.carried_target([g.release_x,g.release_y,g.table_z+g.floor+g.cube_half+.006],yaw+delta)
                else:
                    current=model.world_link_pose(q);goal=sapien.Pose(current.p+[0,0,g.retreat_lift_m],current.q)
                predicted,check=model.plan(goal,stage,.6,stage!='RETREAT_UP')
        lookahead.append(dict(stage=stage,success=check.success,status=check.planner_status,
            validation_samples=check.controller_diag.get('validation_samples',0),collisions=check.controller_diag.get('collisions'),
            cartesian_validation=check.controller_diag.get('cartesian_validation')))
        if predicted is None:
            original.success=False;original.execution_status='rejected';original.planner_status='TiltLookaheadFailed:'+stage;path=None;break
        q=predicted[-1].copy()
        if stage=='DESCEND':relative=model.world_link_pose(q).inv()*cube
    original.controller_diag.update(grasp_candidate=dict(yaw_rad=yaw,requested_tilt_deg=tilt,tilt_deg=actual_tilt,
        grasp_pose=np.r_[grasp.p,grasp.q].tolist(),approach_vector=R[:,2].tolist(),lookahead=lookahead,
        assumption='static cube; open-jaw predicted clearance; replan all physical stages after contact'),
        planning_s=time.perf_counter()-started)
    model.last_result=original
    return path,original


def select(model,target,gripper,yaws):
    from .grasp_search import select as select_candidates
    return select_candidates(model,target,gripper,yaws)
