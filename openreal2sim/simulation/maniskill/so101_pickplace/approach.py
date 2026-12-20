"""Vertical approach with gradual jaw-axis alignment and strict final grasp.

Only approach attitude is allowed to change. Every path still goes through
MPlib/FCL, the 2mm vertical corridor, joint bounds and endpoint acceptance.
"""
import numpy as np
import sapien
from scipy.spatial.transform import Rotation, Slerp
from transforms3d.quaternions import mat2quat


def aligned_descent(model,start,target,qpos):
    origin=(start*model.body_tcp).p;destination=(target*model.body_tcp).p
    if np.linalg.norm(destination[:2]-origin[:2])>.002:
        return {'status':'ApproachStartOutsideVerticalCorridor'},[]
    # Keep the original fast screw solution whenever it also meets final grasp
    # alignment. Only a genuinely changing attitude needs waypoint planning.
    shifted=sapien.Pose(start.p+[0,0,float(destination[2]-origin[2])],start.q)
    fast=model.planner.plan_screw(np.r_[shifted.p,shifted.q],qpos,qpos_step=.025,
        time_step=model.base_env.control_timestep,use_attach=False,use_point_cloud=False,wrt_world=True)
    if fast['status']=='Success':
        limits=np.asarray(model.planner.joint_limits)[:5];values=np.asarray(fast['position'])[:,:5]
        if ((values>=limits[:,0]-1e-6)&(values<=limits[:,1]+1e-6)).all():
            if descent_metrics(model,values,qpos[5],start,target)['accepted']:return fast,[]
    goal,diag=model.plate_goal_qpos(target,False,current_qpos=qpos,joint_margin=.001)
    ik=[dict(fraction=1.,search='strict_grasp_endpoint',solutions=diag)]
    if goal is None:return {'status':'FinalGraspIKFailed'},ik
    endpoint=model.world_link_pose(goal)
    rotations=Slerp([0.,1.],Rotation.from_matrix(np.array([
        start.to_transformation_matrix()[:3,:3],endpoint.to_transformation_matrix()[:3,:3]])))
    count=max(2,int(np.ceil(abs(destination[2]-origin[2])/.004)))
    current=np.asarray(qpos).copy();path=[current[:5]]
    for fraction in np.linspace(0,1,count+1)[1:]:
        point=origin+fraction*(destination-origin)
        R=rotations([fraction]).as_matrix()[0]
        desired=sapien.Pose(point-R@model.body_tcp.p,mat2quat(R))
        if fraction<1:
            next_q,diag=model.plate_goal_qpos(desired,False,current_qpos=current,joint_margin=.001)
            ik.append(dict(fraction=float(fraction),solutions=diag))
        else:next_q=goal
        if next_q is None:return {'status':'ApproachWaypointIKFailed'},ik
        segment=model.planner.plan_qpos_to_qpos([next_q],current,
            time_step=model.base_env.control_timestep,planning_time=.2,use_attach=False,use_point_cloud=False)
        if segment['status']!='Success':return segment,ik
        positions=np.asarray(segment['position'])
        if len(positions)<2:return {'status':'Empty vertical segment'},ik
        path.extend(positions[1:,:5]);current=np.r_[positions[-1,:5],current[5]]
    path=np.asarray(path);path=path[np.r_[True,np.max(np.abs(np.diff(path,axis=0)),axis=1)>1e-8]]
    times,positions,velocity,acceleration,duration=model.planner.TOPP(path,model.base_env.control_timestep)
    return dict(status='Success',position=positions,time=times,velocity=velocity,acceleration=acceleration,duration=duration),ik


def descent_metrics(model,positions,gripper,start,target):
    metrics=model.vertical_path_metrics(positions,gripper,model.body_tcp,start,target,orientation_limit_deg=180.)
    axis=target.to_transformation_matrix()[:3,0];errors=[]
    full=np.column_stack([np.asarray(positions)[:,:5],np.full(len(positions),gripper)])
    for i,end in enumerate(full):
        previous=full[max(0,i-1)];count=max(1,int(np.ceil(np.max(abs(end-previous))/.01)))
        for q in np.linspace(previous,end,count+1):
            R=model.world_link_pose(q).to_transformation_matrix()[:3,:3]
            errors.append(float(np.arccos(np.clip(R[:,0]@axis,-1,1))))
    final=model.world_link_pose(full[-1]);point=(final*model.body_tcp).p
    metrics.update(aligned_descent=True,max_axis_error_to_grasp_rad=max(errors),final_axis_error_to_grasp_rad=errors[-1],
                   final_position_error_m=float(np.linalg.norm(point-(target*model.body_tcp).p)))
    metrics['accepted']=bool(metrics['accepted'] and max(errors)<=np.deg2rad(model.geometry.approach_orientation_limit_deg)+1e-6
                             and errors[-1]<=np.deg2rad(2)+1e-6 and metrics['final_position_error_m']<=.001)
    return metrics
