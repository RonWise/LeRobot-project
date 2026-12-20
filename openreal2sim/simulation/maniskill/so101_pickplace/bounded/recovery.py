"""Conservative in-place expert entry and per-command collision acceptance."""
import numpy as np
from ..executor import Slot
from ...planner_core.stage_result import StageResult
from .adapter import BoundedBatchExpert,validate_positions


def start_recovery(expert,i,case,original_home,cube_pose):
    q=np.asarray(expert.planners[i].qpos()).copy();home=np.asarray(original_home,dtype=np.float32).copy()
    cube=np.asarray(cube_pose,dtype=float)
    if q.shape!=(6,) or home.shape!=(6,) or cube.shape!=(7,) or not np.isfinite(np.r_[q,home,cube]).all():raise ValueError('Invalid recovery snapshot')
    if np.linalg.norm(cube[3:])<1e-9:raise ValueError('Invalid cube quaternion')
    w,x,y,z=cube[3:]/np.linalg.norm(cube[3:])
    yaw=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    case=dict(case,x=float(cube[0]),y=float(cube[1]),yaw=yaw);case.pop('grasp_yaw',None)
    # The policy already approached above the cube. PREGRASP is replanned from
    # the measured pose; do not add another nominal6cm initial lift.
    expert.slots[i]=Slot(case,home_qpos=home,grip=float(q[5]),arm_target=q[:5].copy(),index=0)
    p=expert.planners[i];p.case=case;p.episode_generation+=1


def validate_command_path(model,target,stage,attached):
    from ..grasp_tilt import cube_path_collisions
    target=np.asarray(target,dtype=np.float32);start=model.qpos();limits=np.asarray(model.planner.joint_limits)
    if np.asarray(start).shape!=(6,) or not np.isfinite(start).all():raise ValueError('Invalid measured command start')
    checked=0;bad=[];status='Success'
    if target.shape!=(6,) or not np.isfinite(target).all() or (target<limits[:,0]-1e-6).any() or (target>limits[:,1]+1e-6).any():
        status='JointLimitValidationFailed'
    else:
        model.sync_attachment(attached)
        cube=model.world_link_pose(start)*model.object_relative()
        count=max(1,int(np.ceil(np.max(abs(target-start))/.01)))
        if count>1000:status='RecoveryJumpRejected'
        else:
            for q in np.linspace(start,target,count+1):
                n,bad=model.validate(q[None],float(q[5]),attached,stage=='LIFT');checked+=n
                if not bad and not attached:
                    n,bad=cube_path_collisions(model,q[None],float(q[5]),cube,
                        allow_jaws=stage in ('DESCEND','CLOSE','OPEN','RETREAT_UP'))
                    checked+=n
                if bad:break
    ok=status=='Success' and not bad and checked>0
    result=StageResult(stage_name=stage,success=ok,planner_status=status,execution_status='queued' if ok else 'rejected',
        controller_diag=dict(validation_samples=checked,collisions=bad,recovery_command=True,full_gripper_sweep=True))
    return (target[None] if ok else None),result


class RecoveryExpert(BoundedBatchExpert):
    def takeover(self,case,original_home,cube_pose):
        if self.base.num_envs!=1:raise ValueError('DAgger v1 supports one environment')
        start_recovery(self,0,case,original_home,cube_pose)
        self.last_receipt=None

    def advance(self,i=0):
        action,error=super().advance(i)
        if error or action is None:return action,error
        p=self.planners[i];s=self.slots[i];relative=p.object_relative();before=self.state_digest()
        attached=s.stage in ('LIFT','RETENTION_CHECK','TRANSPORT','TRANSPORT_HOLD','PLACE_DESCEND')
        payload=dict(op='check_command',slot=i,qpos=p.qpos().tolist(),object_relative=np.r_[relative.p,relative.q].tolist(),
                     command=np.asarray(action).tolist(),stage=s.stage,attached=attached)
        context=dict(case_id=s.case['id'],episode_generation=p.episode_generation,slot=i,stage=s.stage,snapshot_sha256=before)
        result=self.pool.map([dict(payload=payload,context=context)])[0]
        if before!=self.state_digest():raise RuntimeError('Recovery validation changed simulation')
        if result.failure is not None:return None,result.failure.status
        response=result.response;check=StageResult(**response['stage_result'])
        positions=validate_positions(response['positions'],check,s.stage,p.limits)
        if positions is None:return None,'recovery_command_collision_or_limits'
        if positions.shape!=(1,6) or not np.array_equal(positions[0],np.asarray(action,np.float32)):
            raise ValueError('Recovery validator changed command')
        from openreal2sim.learning.so101.dagger.contract import command_digest
        self.last_receipt=dict(command_sha256=command_digest(action),success=True,
            validation_samples=check.controller_diag['validation_samples'],collisions=[],stage=s.stage,
            snapshot_sha256=before,request_id=response['request_id'])
        return action,None
