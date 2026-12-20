"""Canonical candidate enumeration and deterministic reduction shared by both runners."""
import numpy as np
from ..planner_core.stage_result import StageResult


def requests(model,target,gripper,yaws):
    point=(target*model.body_tcp).p
    tilts=(None,*model.geometry.grasp_tilt_candidates_deg)
    calls=[]
    for yaw in yaws:
        for tilt in tilts:
            kwargs={'grasp_candidate_yaw':float(yaw)}
            if tilt is not None:kwargs['grasp_candidate_tilt_deg']=float(tilt)
            calls.append(((model.tcp_target(point,float(yaw)),'PREGRASP',gripper,False),kwargs))
    return calls


def choose(model,calls,results,current_qpos=None):
    if len(calls)!=len(results):raise ValueError('incomplete grasp candidate results')
    tilted=bool(model.geometry.grasp_tilt_candidates_deg)
    current=model.qpos() if current_qpos is None else current_qpos
    limits=np.asarray(model.limits if hasattr(model,'limits') else model.planner.joint_limits)[:5]
    rows=[];valid=[];last=None
    for (_,kwargs),(path,result) in zip(calls,results):
        yaw=kwargs['grasp_candidate_yaw'];tilt=kwargs.get('grasp_candidate_tilt_deg')
        d=result.controller_diag;last=result
        row=dict(yaw_rad=yaw,success=bool(result.success),status=result.planner_status,
            candidate=d.get('grasp_candidate'),planning_s=d.get('planning_s',0.),
            request_id=d.get('request_id'),rpc_wall_s=d.get('rpc_wall_s'),bounded_failure=d.get('bounded_failure'),
            worker_index=d.get('worker_index'),barrier_id=d.get('barrier_id'))
        if tilted:row.update(requested_tilt_deg=tilt,tilt_endpoint=d.get('tilt_endpoint'))
        else:row['approach_relaxed']=d.get('approach_relaxed',False)
        rows.append(row)
        if path is not None and result.success:
            q=path[-1,:5];delta=np.abs(q-current[:5]);margin=np.minimum(q-limits[:,0],limits[:,1]-q)
            score=float(np.linalg.norm(delta)+.5*delta[4]+.02/(.02+max(0.,float(margin.min()))))
            row['score']=score
            if not tilted:row['wrist_delta_deg']=float(np.rad2deg(delta[4]))
            valid.append((score,yaw,tilt,path,result))
    if valid:
        # min is stable: completion order never decides equal-score candidates.
        _,yaw,tilt,path,result=min(valid,key=lambda v:(False if tilted else v[4].controller_diag.get('approach_relaxed',False),v[0]))
        selection=dict(selected_yaw_rad=yaw,lookahead_success=True,candidates=rows)
        if tilted:
            c=result.controller_diag.get('grasp_candidate',{})
            selection.update(selected_tilt_deg=c.get('tilt_deg'),requested_tilt_deg=tilt,
                selected_grasp_pose=c.get('grasp_pose'),approach_vector=c.get('approach_vector'))
        else:result.controller_diag['selected_candidate_planning_s']=result.controller_diag.get('planning_s',0.)
        print(f'[GraspSearch] selected yaw={np.rad2deg(yaw)%360:.1f} tilt={selection.get("selected_tilt_deg")}; {len(valid)}/{len(rows)} accepted',flush=True)
    else:
        path=None;result=last or StageResult(stage_name='PREGRASP',success=False,planner_status='NoGraspCandidates',execution_status='rejected',controller_diag={})
        result.success=False;result.execution_status='rejected'
        selection=dict(selected_yaw_rad=None,lookahead_success=False,candidates=rows)
        if tilted:selection.update(selected_tilt_deg=None,selected_grasp_pose=None)
        print(f'[GraspSearch] no accepted candidates: 0/{len(rows)}',flush=True)
    result.controller_diag['grasp_selection']=selection
    result.controller_diag['planning_s']=sum(row['planning_s'] for row in rows)
    model.last_result=result
    return path,result


def select(model,target,gripper,yaws):
    calls=requests(model,target,gripper,yaws)
    return choose(model,calls,[model.plan(*args,**kwargs) for args,kwargs in calls])
