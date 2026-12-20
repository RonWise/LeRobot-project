"""Expert stages shared by the batch planner and supervised recovery."""
import dataclasses, math
from collections import deque
import numpy as np
import sapien
from .planner import SlotPlanner

STAGES=['OPEN_INITIAL','PREGRASP','DESCEND','CLOSE','LIFT','RETENTION_CHECK','TRANSPORT','TRANSPORT_HOLD','PLACE_DESCEND','OPEN','RETREAT','STABLE_PLACEMENT_CHECK']
PLATE_STAGES=['INITIAL_LIFT','PREGRASP','OPEN_PREGRASP','DESCEND','CLOSE',
    'LIFT','RETENTION_CHECK','TRANSPORT','TRANSPORT_HOLD','PLACE_DESCEND','OPEN',
    'RETREAT_UP','CLOSE_EMPTY','RETURN_HOME','STABLE_PLACEMENT_CHECK']
PICK_STAGES=['INITIAL_LIFT','PREGRASP','OPEN_PREGRASP','DESCEND','CLOSE','LIFT','PICK_HOLD']
HOLD={'PICK_HOLD':60,'OPEN_INITIAL':12,'OPEN_PREGRASP':12,'CLOSE_EMPTY':16,'CLOSE':16,'RETENTION_CHECK':6,'TRANSPORT_HOLD':6,'OPEN':16,'STABLE_PLACEMENT_CHECK':60}
@dataclasses.dataclass
class Slot:
    case:dict
    index:int=-1
    queue:deque=dataclasses.field(default_factory=deque)
    stage:str='RESET'
    grip:float=.6
    plans:list=dataclasses.field(default_factory=list)
    grasp:object=None
    last_target:object=None
    stage_ticks:int=0
    completed:list=dataclasses.field(default_factory=list)
    home_qpos:object=None
    grasp_yaw:object=None
    arm_target:object=None
    grasp_pose:object=None

@dataclasses.dataclass
class PlanIntent:
    method: str
    args: tuple
    kwargs: dict = dataclasses.field(default_factory=dict)

class BatchExpert:
    def __init__(self,env,cache):
        self.env=env;self.base=env.unwrapped;self.slots=[None]*self.base.num_envs
        self.planners=[SlotPlanner(env,i,cache) for i in range(self.base.num_envs)]
    def start(self,i,case):
        home=self.planners[i].qpos()
        # Preserve the measured initial aperture until OPEN_PREGRASP.
        self.slots[i]=Slot(case,home_qpos=home,grip=float(home[5]),arm_target=home[:5].copy())
    def flag(self,key,i):return bool(self.base.get_info()[key][i])
    def advance(self,i):
        steps=self.advance_steps(i)
        try:
            intent=next(steps)
            while True:
                result=getattr(self.planners[i],intent.method)(*intent.args,**intent.kwargs)
                intent=steps.send(result)
        except StopIteration as done:
            return done.value

    def advance_steps(self,i):
        """Yield planning intents; all FSM mutations execute on the coordinator."""
        s=self.slots[i];p=self.planners[i];g=self.base.task_geometry
        if s.queue:return s.queue.popleft(),None
        if s.stage!='RESET':
            if s.stage in ['CLOSE','TRANSPORT_HOLD'] and not self.flag('grip',i):return None,'grasp_lost_at_'+s.stage
            if s.stage=='RETENTION_CHECK' and not self.flag('lifted',i):return None,'lift_not_confirmed'
            if s.stage=='TRANSPORT_HOLD' and not self.flag('retained',i):return None,'transport_not_confirmed'
            if s.stage in ['OPEN','OPEN_PREGRASP'] and not self.flag('open',i):return None,'release_not_confirmed'
            if s.stage=='CLOSE_EMPTY' and p.qpos()[5]>.05:return None,'empty_close_not_confirmed'
            if s.stage=='PICK_HOLD':return None,'pick_hold_timeout'
            if s.stage=='STABLE_PLACEMENT_CHECK':return None,'placement_dwell_timeout'
            if s.last_target is not None and s.stage in ['INITIAL_LIFT','PREGRASP','DESCEND','LIFT','TRANSPORT','PLACE_DESCEND','RETREAT','RETREAT_UP']:
                pose=self.base.agent.finger1_link.pose[i].sp
                error=float(np.linalg.norm(pose.p-s.last_target.p))
                if error>.012:return None,'tracking_error_'+s.stage
            if s.stage=='RETURN_HOME' and np.max(np.abs(p.qpos()[:5]-s.home_qpos[:5]))>.04:
                return None,'tracking_error_RETURN_HOME'
            s.completed.append(s.stage)
        stages=PICK_STAGES if g.task_type=='pick_up' else (PLATE_STAGES if g.kind=='plate' else STAGES)
        s.index+=1;s.stage=stages[s.index];s.stage_ticks=0
        if s.stage in HOLD:
            if s.stage in ['OPEN_INITIAL','OPEN_PREGRASP','OPEN']:s.grip=.6
            if s.stage in ['CLOSE','CLOSE_EMPTY']:
                s.grip=max(-.15,g.joint_limits_rad[5][0]) if g.joint_limits_rad else -.15
            # Preserve the last planned setpoint: measured load deflection is
            # feedback, never a new command during gripper/settling holds.
            action=np.r_[s.arm_target,s.grip].astype('float32')
            s.queue=deque(action.copy() for _ in range(HOLD[s.stage]))
        else:
            yaw=s.grasp_yaw if s.grasp_yaw is not None else s.case.get('grasp_yaw',s.case.get('yaw',0.)+g.grasp_yaw_offset)
            if s.stage=='PREGRASP':s.grasp=self.base.cube.pose.p[i].cpu().numpy().copy()
            attached=s.stage in ['LIFT','TRANSPORT','PLACE_DESCEND']
            if g.kind=='plate' and s.stage in ['TRANSPORT','PLACE_DESCEND']:
                base_xy=self.base.agent.robot.pose.p[i,:2].cpu().numpy()
                source_angle=np.arctan2(*(s.grasp[:2]-base_xy)[::-1])
                target_angle=np.arctan2(*(np.array([g.release_x,g.release_y])-base_xy)[::-1])
                yaw+=target_angle-source_angle
            if s.stage=='INITIAL_LIFT':
                current=self.base.agent.finger1_link.pose[i].sp
                target=sapien.Pose(current.p+[0,0,g.initial_lift_m],current.q)
            elif s.stage=='PREGRASP':target=p.tcp_target(s.grasp+[0,0,g.pregrasp_height_m],yaw)
            elif s.stage=='DESCEND':target=s.grasp_pose if s.grasp_pose is not None else p.tcp_target(s.grasp,yaw)
            elif s.stage=='LIFT':target=p.tcp_target(s.grasp+[0,0,g.lift_height_m],yaw)
            elif s.stage=='TRANSPORT':target=p.carried_target([g.release_x,g.release_y,s.grasp[2]+g.lift_height_m],yaw)
            elif s.stage=='PLACE_DESCEND':target=p.carried_target([g.release_x,g.release_y,g.table_z+g.floor+g.cube_half+.006],yaw)
            elif s.stage=='RETREAT':target=sapien.Pose(s.last_target.p+[-.045,0,.05],s.last_target.q)
            elif s.stage=='RETREAT_UP':
                current=self.base.agent.finger1_link.pose[i].sp
                target=sapien.Pose(current.p+[0,0,g.retreat_lift_m],current.q)
            elif s.stage=='RETURN_HOME':target=self.base.agent.finger1_link.pose[i].sp
            if s.stage=='PREGRASP' and g.kind=='plate' and g.grasp_search:
                yaws=[yaw] if 'grasp_yaw' in s.case else [yaw+k*np.pi/2 for k in range(4)]
                plan,result=yield PlanIntent('select_grasp',(target,s.grip,False),{'yaws':yaws})
                s.grasp_yaw=result.controller_diag['grasp_selection']['selected_yaw_rad']
                grasp=result.controller_diag['grasp_selection'].get('selected_grasp_pose')
                if grasp is not None:s.grasp_pose=sapien.Pose(grasp[:3],grasp[3:])
            elif s.stage=='RETURN_HOME':
                goal=s.home_qpos.copy();goal[5]=s.grip
                plan,result=yield PlanIntent('plan',(target,s.stage,s.grip,False),{'joint_goal':goal})
            elif s.stage=='DESCEND' and s.grasp_pose is not None:
                plan,result=yield PlanIntent('plan',(target,s.stage,s.grip,False),{'directional_approach':True})
            else:plan,result=yield PlanIntent('plan',(target,s.stage,s.grip,attached))
            s.plans.append(dataclasses.asdict(result));s.last_target=target
            resolved=result.controller_diag.get('resolved_goal_pose')
            if resolved is not None:s.last_target=sapien.Pose(resolved[:3],resolved[3:])
            if plan is None:return None,'planning_'+s.stage
            if len(plan)>math.ceil(g.motion_stage_timeout_s/self.base.control_timestep):return None,'stage_deadline_'+s.stage
            s.arm_target=plan[-1,:5].copy()
            s.queue=deque(plan)
        return s.queue.popleft(),None
