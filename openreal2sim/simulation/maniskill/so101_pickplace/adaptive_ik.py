"""Position-first carry IK: hard task bounds, soft orientation/posture objective.

Uses the same model/FCL as SlotPlanner. No dynamics, relaxed collision checks or
URDF changes. Analogous priority to RC5, with hard acceptance for offline paths.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares, minimize
from transforms3d.quaternions import quat2mat


def solve(planner,target,attached,current,joint_margin,orientation_limit_deg,upright_object=False):
    pl=planner.planner
    limits=np.asarray(pl.joint_limits)[:5]
    low,high=limits[:,0]+joint_margin,limits[:,1]-joint_margin
    offset=(planner.object_relative() if attached else planner.body_tcp).p.astype(float)
    object_R=quat2mat(planner.object_relative().q.astype(float)) if upright_object else None
    base_R=quat2mat(planner.base_pose.q.astype(float));base_p=planner.base_pose.p.astype(float)
    desired_R=quat2mat(target.q.astype(float));point=target.p.astype(float)+desired_R@offset
    orientation_bound=2*np.sqrt(2)*np.sin(np.deg2rad(orientation_limit_deg)/2)
    qref=np.clip(np.asarray(current)[:5],low+1e-7,high-1e-7)
    # Cache only within this solve: fixed world/base/attachment/target. Exact
    # float tuples preserve finite-difference perturbations and all tolerances.
    @lru_cache(maxsize=128)
    def cached_errors(x):
        pl.pinocchio_model.compute_forward_kinematics(np.r_[x,current[5]])
        pose=pl.pinocchio_model.get_link_pose(pl.move_group_link_id)
        R=base_R@quat2mat(pose[3:]);p=base_p+base_R@pose[:3]+R@offset
        return p-point,R-desired_R,R
    def errors(x):
        return cached_errors(tuple(x))
    def objective(x):
        p,dR,R=errors(x)
        return np.sum(dR*dR)/orientation_bound**2 + .01*np.sum((x-qref)**2)
    def constraints(x):
        p,dR,R=errors(x)
        values=[1-np.sum(p*p)/.0008**2,1-np.sum(dR*dR)/orientation_bound**2,R[2,2]-(0. if planner.geometry.grasp_tilt_candidates_deg else np.cos(np.pi/4))]
        if upright_object:values.append((R@object_R)[2,2]-np.cos(np.deg2rad(1.5)))
        return np.array(values)
    seeds=[qref]
    if planner.geometry.ik_seed_qpos:seeds.append(np.clip(planner.geometry.ik_seed_qpos[:5],low+1e-7,high-1e-7))
    diagnostics=[]
    for seed in seeds:
        # Solve the primary task first; orientation is subsequently optimized
        # within the hard position/attitude constraints, not traded for XYZ.
        # Orientation-aware initialization avoids choosing the wrong wrist branch;
        # SLSQP below still enforces XYZ as a hard primary constraint.
        pos=least_squares(lambda x:np.r_[errors(x)[0]/.001,errors(x)[1].ravel()/orientation_bound,.01*(x-qref)],seed,
                          bounds=(low,high),max_nfev=60,ftol=1e-9,xtol=1e-9,gtol=1e-10)
        fit=minimize(objective,pos.x,method='SLSQP',bounds=list(zip(low,high)),
                     constraints=[dict(type='ineq',fun=constraints)],
                     options=dict(maxiter=70,ftol=1e-8))
        p,dR,R=errors(fit.x);q=np.r_[fit.x,current[5]]
        angle=2*np.arcsin(np.clip(np.linalg.norm(dR)/(2*np.sqrt(2)),0,1))
        axis=np.linalg.norm(R[:,0]-desired_R[:,0])
        collisions=pl.check_for_env_collision(qpos=q,use_attach=attached)+pl.check_for_self_collision(qpos=q)
        accepted=(np.isfinite(q).all() and np.linalg.norm(p)<.001 and
                  angle<=np.deg2rad(orientation_limit_deg)+1e-7 and R[2,2]>=(0. if planner.geometry.grasp_tilt_candidates_deg else np.cos(np.pi/4)) and not collisions
                  and (not upright_object or (R@object_R)[2,2]>=np.cos(np.deg2rad(2))))
        diagnostics.append(dict(search='position_first_constrained',
            fk_evaluations=cached_errors.cache_info().misses,fk_cache_hits=cached_errors.cache_info().hits,position_error_m=float(np.linalg.norm(p)),
            closing_axis_chord_error=float(axis),orientation_error_rad=float(angle),down_cos=float(R[2,2]),
            qpos=q.tolist(),seed=np.asarray(seed).tolist(),nfev=int(fit.nfev),endpoint_collisions=len(collisions),
            object_up_cos=None if not upright_object else float((R@object_R)[2,2]),optimizer_success=bool(fit.success),optimizer_message=str(fit.message),accepted=bool(accepted)))
        if accepted:return q,diagnostics
    return None,diagnostics
