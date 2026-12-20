"""GPU-slot snapshots, independent CPU workers and one synchronous commit barrier."""
import dataclasses,hashlib,json,time
from contextlib import contextmanager
from collections import defaultdict
import numpy as np
import sapien
import torch
from ..planner import SlotPlanner
from ..executor import BatchExpert,Slot
from ...planner_core.stage_result import StageResult
from .client import PlanningClient,WorkerFailure
from .pool import PlanningPool
from ..grasp_search import requests as grasp_requests, choose as choose_grasp


def make_spec(base,urdf):
    robot=base.agent.robot;poses=robot.pose.raw_pose.cpu().numpy()
    # GPU scene-offset subtraction introduces sub-micrometre float32 roundoff.
    if not np.allclose(poses,np.repeat(poses[:1],len(poses),axis=0),rtol=0,atol=1e-6):raise ValueError('one shared planning model requires equal per-slot robot base poses: '+repr(poses))
    return {'urdf':str(urdf),'base_pose':poses[0].tolist(),'base_pose_max_slot_roundoff':float(np.max(np.abs(poses-poses[:1]))),'link_names':[x.name for x in robot.links],
        'joint_names':[x.name for x in robot.active_joints],'geometry':dataclasses.asdict(base.task_geometry),'control_timestep':base.control_timestep}


def validate_positions(positions,result,stage,limits):
    if result.stage_name!=stage:raise ValueError('stage response mismatch')
    if not result.success:
        if positions is not None:raise ValueError('rejected plan contains executable targets')
        return None
    if result.planner_status!='Success' or result.execution_status!='queued' or result.controller_diag.get('collisions') or result.controller_diag.get('validation_samples',0)<=0:raise ValueError('missing completed acceptance validation')
    q=np.asarray(positions,dtype=np.float32)
    if q.ndim!=2 or q.shape[1]!=6 or len(q)==0 or not np.isfinite(q).all():raise ValueError('invalid trajectory shape/values')
    limits=np.asarray(limits)
    if (q<limits[:,0]-1e-6).any() or (q>limits[:,1]+1e-6).any():raise ValueError('trajectory outside joint limits')
    return q

class SlotProxy:
    qpos=SlotPlanner.qpos
    object_relative=SlotPlanner.object_relative
    tcp_target=SlotPlanner.tcp_target
    carried_target=SlotPlanner.carried_target
    select_grasp=SlotPlanner.select_grasp
    def __init__(self,env,slot,client,audit):
        self.slot=slot;self.base_env=env.unwrapped;self.env_agent=self.base_env.agent;self.robot=self.env_agent.robot
        self.client=client;self.audit=audit;self.last_result=None;self.case=None;self.episode_generation=0
        self.geometry=self.base_env.task_geometry
        model=client.ready['model'];tcp=model['body_tcp'];self.body_tcp=sapien.Pose(tcp[:3],tcp[3:]);self.limits=model['joint_limits']
    def plan(self,target,stage,gripper,attached=False,joint_goal=None,grasp_candidate_yaw=None,grasp_candidate_tilt_deg=None,directional_approach=False):
        relative=self.object_relative();q=self.qpos();payload={'slot':self.slot,'qpos':q.tolist(),'target':np.r_[target.p,target.q].tolist(),
            'object_relative':np.r_[relative.p,relative.q].tolist(),'stage':stage,'gripper':gripper,'attached':attached,'op':'plan'}
        if grasp_candidate_yaw is not None:payload['grasp_candidate_yaw']=float(grasp_candidate_yaw)
        if grasp_candidate_tilt_deg is not None:payload['grasp_candidate_tilt_deg']=float(grasp_candidate_tilt_deg)
        if directional_approach:payload['directional_approach']=True
        if joint_goal is not None:payload['joint_goal']=np.asarray(joint_goal).tolist()
        context={'slot':self.slot,'case_id':self.case['id'],'episode_generation':self.episode_generation,'stage':stage}
        # Explicitly enabled qualification only: reproduce the real native hang in one slot.
        injection=getattr(self,'injection',None)
        if injection and not injection['used'] and self.case['id']==injection['case_id'] and stage==injection['stage']:
            payload.update(op='collision_probe',query_qpos=injection['qpos']);injection['used']=True
        before=self.audit();failure=None;response=None
        try:
            recovery_s=self.client.prepare()
            response=self.client.request(payload,context)
            if payload['op']!='plan':raise ValueError('fault probe unexpectedly returned; qualification cannot continue as a plan')
            result=StageResult(**response['stage_result']);positions=validate_positions(response['positions'],result,stage,self.limits)
            result.controller_diag.update(request_id=response['request_id'],worker_generation=response['generation'],worker_pid=response['worker_pid'],rpc_wall_s=response['rpc_wall_s'],worker_recovery_s=recovery_s)
        except WorkerFailure as exc:
            failure=(exc.status,exc.details)
        except (ValueError,TypeError,KeyError) as exc:
            self.client._kill();failure=('PlanningProtocolError',{'error':str(exc)})
        after=self.audit();unchanged=before==after
        self.client.event('simulator_unchanged_during_request',context=context,unchanged=unchanged,before=before,after=after)
        if not unchanged:raise RuntimeError('planning wait changed simulator or per-slot queues')
        if failure:
            status,details=failure;positions=None
            result=StageResult(stage_name=stage,success=False,planner_status=status,execution_status='rejected',controller_diag={
                'slot':self.slot,'planning_s':details.get('rpc_wall_s',0.),'current_qpos':q.tolist(),'target_pose':payload['target'],
                'attached_cube':attached,'attached_fcl_validation':False,'point_cloud':attached and stage!='LIFT','initial_support_pair':stage=='LIFT',
                'validation_samples':0,'collisions':[],'bounded_failure':details})
        result.controller_diag['simulator_unchanged_during_request']=unchanged;self.last_result=result
        return positions,result

    def prepare_intent(self,intent,barrier_id,snapshot_hash):
        q=self.qpos();relative=self.object_relative()
        calls=grasp_requests(self,intent.args[0],intent.args[1],intent.kwargs['yaws']) if intent.method=='select_grasp' else [(intent.args,intent.kwargs)]
        jobs=[]
        for candidate_index,(args,kwargs) in enumerate(calls):
            target,stage,gripper,attached=args
            payload=dict(slot=self.slot,qpos=q.tolist(),target=np.r_[target.p,target.q].tolist(),
                object_relative=np.r_[relative.p,relative.q].tolist(),stage=stage,gripper=gripper,attached=attached,op='plan')
            for key,value in kwargs.items():payload[key]=value.tolist() if isinstance(value,np.ndarray) else value
            context=dict(slot=self.slot,case_id=self.case['id'],episode_generation=self.episode_generation,
                stage=stage,barrier_id=barrier_id,candidate_index=candidate_index,snapshot_sha256=snapshot_hash)
            injection=getattr(self,'injection',None)
            if injection and not injection['used'] and self.case['id']==injection['case_id'] and stage==injection['stage']:
                payload.update(op='collision_probe',query_qpos=injection['qpos']);injection['used']=True
            jobs.append(dict(payload=payload,context=context))
        return dict(intent=intent,calls=calls,jobs=jobs,qpos=q)

    def resolve_intent(self,prepared,outcomes):
        results=[]
        for job,row in zip(prepared['jobs'],outcomes):
            payload=job['payload'];context=job['context'];stage=payload['stage']
            if context['case_id']!=self.case['id'] or context['episode_generation']!=self.episode_generation or context['slot']!=self.slot:
                raise RuntimeError('stale episode context at planning barrier')
            failure=row.failure
            if failure is None:
                try:
                    response=row.response
                    if payload['op']!='plan':raise ValueError('fault probe unexpectedly returned')
                    result=StageResult(**response['stage_result'])
                    positions=validate_positions(response['positions'],result,stage,self.limits)
                    result.controller_diag.update(request_id=response['request_id'],worker_generation=response['generation'],
                        worker_pid=response['worker_pid'],rpc_wall_s=response['rpc_wall_s'],worker_recovery_s=row.recovery_s)
                except (ValueError,TypeError,KeyError) as exc:
                    failure=WorkerFailure('PlanningProtocolError',{'error':str(exc)})
            if failure is not None:
                positions=None
                result=StageResult(stage_name=stage,success=False,planner_status=failure.status,execution_status='rejected',
                    controller_diag=dict(slot=self.slot,planning_s=failure.details.get('rpc_wall_s',0.),
                        current_qpos=payload['qpos'],target_pose=payload['target'],attached_cube=payload['attached'],
                        attached_fcl_validation=False,point_cloud=payload['attached'] and stage!='LIFT',initial_support_pair=stage=='LIFT',
                        validation_samples=0,collisions=[],bounded_failure=failure.details,worker_recovery_s=row.recovery_s))
            result.controller_diag.update(simulator_unchanged_during_request=True,barrier_id=context['barrier_id'],
                worker_index=row.worker_index,queue_wait_s=row.queue_wait_s)
            results.append((positions,result))
        if len(results)!=len(prepared['calls']):raise RuntimeError('incomplete candidate barrier')
        if prepared['intent'].method=='select_grasp':
            return choose_grasp(self,prepared['calls'],results,current_qpos=prepared['qpos'])
        self.last_result=results[0][1]
        return results[0]

class BoundedBatchExpert(BatchExpert):
    def __init__(self,env,cache,out,timeout=5.,injection=None,workers=8):
        self.env=env;self.base=env.unwrapped;self.slots=[None]*self.base.num_envs
        self.pool=PlanningPool(make_spec(self.base,cache),out,timeout,workers=workers,diagnostic=injection is not None)
        self.client=self.pool  # Read-only aggregate events for historical summary consumers.
        self.planners=[SlotProxy(env,i,self.pool,self.state_digest) for i in range(self.base.num_envs)]
        self.barrier_sequence=0;self.barrier_stats=[]
        if injection:
            for p in self.planners:p.injection=injection
    def state_digest(self):
        b=self.base;h=hashlib.sha256()
        for t in [b.agent.robot.get_qpos(),b.agent.robot.get_qvel(),b.cube.pose.raw_pose,b.cube.linear_velocity,b.cube.angular_velocity,b.agent.controller._target_qpos,b._elapsed_steps,b.substeps_total,b.episode_forces,b.home_qpos]:h.update(t.cpu().numpy().tobytes())
        for key,value in sorted(vars(b.history).items()):
            if isinstance(value,torch.Tensor):h.update(key.encode());h.update(value.cpu().numpy().tobytes())
        for s in self.slots:
            if s is None:h.update(b'parked');continue
            h.update(json.dumps([s.case,s.index,s.stage,s.stage_ticks,s.grip,s.completed,s.grasp_yaw,None if s.grasp_pose is None else np.r_[s.grasp_pose.p,s.grasp_pose.q].tolist()],sort_keys=True).encode())
            for q in s.queue:h.update(np.asarray(q).tobytes())
        return h.hexdigest()
    def start(self,i,case):
        super().start(i,case);p=self.planners[i];p.case=case;p.episode_generation+=1
    def _checked_action(self,i,result):
        action,error=result
        if error and error.startswith('planning_'):
            status=self.planners[i].last_result.planner_status
            if status in ['PlanningTimeout','PlanningWorkerError','PlanningProtocolError']:return None,status+'_'+self.slots[i].stage
        return action,error
    @contextmanager
    def _timed(self,name):
        if not hasattr(self,'timing'):self.timing=defaultdict(float)
        started=time.perf_counter()
        try:yield
        finally:self.timing[name]+=time.perf_counter()-started
    def advance_all(self,indices):
        """No worker accesses the simulator. No result commits until all RPCs finish."""
        results={};suspended={};prepared={}
        try:
            with self._timed('fsm_s'):
                for i in indices:
                    steps=self.advance_steps(i)
                    try:intent=next(steps)
                    except StopIteration as done:results[i]=self._checked_action(i,done.value)
                    else:suspended[i]=(steps,intent)
            if not suspended:return results
            self.barrier_sequence+=1;bid=self.barrier_sequence
            with self._timed('snapshot_s'):before=self.state_digest()
            with self._timed('prepare_s'):
                for i,(_,intent) in suspended.items():
                    prepared[i]=self.planners[i].prepare_intent(intent,bid,before)
                # Round-robin candidates across slots prevents one episode monopolizing
                # the queue, while each slot's candidate order remains canonical.
                jobs=[];owners=[]
                for k in range(max(len(p['jobs']) for p in prepared.values())):
                    for i,p in prepared.items():
                        if k<len(p['jobs']):jobs.append(p['jobs'][k]);owners.append((i,k))
            started=time.perf_counter()
            with self._timed('pool_wait_s'):outcomes=self.pool.map(jobs)
            with self._timed('snapshot_s'):after=self.state_digest()
            unchanged=before==after
            self.pool.event('simulator_unchanged_during_barrier',barrier_id=bid,unchanged=unchanged,before=before,after=after)
            if not unchanged:raise RuntimeError('planning barrier changed simulator or per-slot queues')
            if len(outcomes)!=len(jobs):raise RuntimeError('incomplete planning barrier')
            with self._timed('resolve_s'):
                grouped={i:[None]*len(p['jobs']) for i,p in prepared.items()}
                for (i,k),outcome in zip(owners,outcomes):grouped[i][k]=outcome
                # Resolve all responses before committing any FSM queues.
                resolved={i:self.planners[i].resolve_intent(p,grouped[i]) for i,p in prepared.items()}
            self.barrier_stats.append(dict(barrier_id=bid,requests=len(jobs),slots=list(prepared),
                wall_s=time.perf_counter()-started,unchanged=True))
            with self._timed('commit_s'):
                for i,(steps,_) in suspended.items():
                    try:steps.send(resolved[i])
                    except StopIteration as done:results[i]=self._checked_action(i,done.value)
                    else:raise RuntimeError('FSM yielded more than one planning intent in a tick')
            return results
        finally:
            for steps,_ in suspended.values():steps.close()
    def advance(self,i):return self.advance_all([i])[i]
    def close(self):self.pool.close()
