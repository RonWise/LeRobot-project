"""Optional DAgger mode of the existing live viewer; no second simulator loop."""
import copy
import json
from pathlib import Path
import numpy as np
from ..live_policy import LiveRollout,snapshot_policy_observation
from ..dataset_io.jobs import atomic_json
from .contract import Trigger,decide,read_protocol,local_path,validate_continuation,ROOT


def physical_snapshot(base):
    values=dict(qpos=base.agent.robot.get_qpos(),qvel=base.agent.robot.get_qvel(),cube=base.cube.pose.raw_pose,
        cube_linear_velocity=base.cube.linear_velocity,cube_angular_velocity=base.cube.angular_velocity,
        target=base.agent.controller._target_qpos,home=base.home_qpos,clock=base._elapsed_steps,
        terminal=base.task_terminal,forces=base.episode_forces,forbidden=base.forbidden_seen,substeps=base.substeps_total)
    values.update({'history_'+k:v for k,v in vars(base.history).items() if hasattr(v,'detach')})
    return {k:v.detach().cpu().numpy().copy() for k,v in values.items()}


from .rollout_snapshot import snapshot_digest


class DaggerRollout(LiveRollout):
    def __init__(self,env,args,context):
        if args.lerobot_output:raise ValueError('Export accepted corrections after collection, never interactive prefixes')
        self.plan=read_protocol(args.dagger_protocol)
        self.case=next((c for c in self.plan['cases'] if str(c['id'])==str(args.dagger_case)),None)
        if self.case is None:raise ValueError('Attempt not in frozen DAgger protocol')
        if local_path(args.config_path).resolve()!=local_path(self.case['config']).resolve():raise ValueError('Wrong parent scene')
        self.trigger=Trigger(**self.plan['trigger'])
        self.expert=None;self.correction=None;self.expert_active=False;self.finished=False
        self.controlled_stop=False;self.stop_reason=None;self.previous=None;self.receipts=[];self.takeover=None
        super().__init__(env,args,context)
        try:
            if self.model['action_dim']!=6 or self.model['model_sha256']!=self.plan['checkpoint_sha256']:
                raise ValueError('Wrong DAgger model/action contract')
            if context.instruction!=self.plan['instruction']:raise ValueError('Wrong DAgger task prompt')
            if (args.seed,args.policy_seed,args.max_steps,context.key)!=(self.case['scene_seed'],self.case['policy_seed'],self.plan['horizon'],self.case['scene_key']):
                raise ValueError('Runtime seed/horizon/scene differs from frozen DAgger protocol')
            from ..tcp_contract import URDFKinematics
            self.tcp_offset=URDFKinematics(ROOT/'assets/robots/so101/so101.urdf').body_tcp[:3,3]
        except BaseException:
            self.client.close();self.recorder.close()
            raise

    def reset(self,observation):
        if self.takeover is not None or self.finished:raise ValueError('One episode per DAgger viewer; no reset after takeover')
        super().reset(observation)
        if (self.protocol['chunk_size'],self.protocol['action_steps'])!=(50,20):raise ValueError('DAgger expects H50/K20')
        self.original_home=self.observed_state[0].copy()
        base=self.env.unwrapped
        if not np.array_equal(base.home_qpos[0].cpu().numpy(),self.original_home[:5]):raise ValueError('Home mismatch at reset')

    def state(self):
        b=self.env.unwrapped;info=b.get_info()
        link=b.agent.finger1_link.pose[0].sp.to_transformation_matrix()
        cube=b.cube.pose[0].sp.to_transformation_matrix();point=link[:3,3]+link[:3,:3]@self.tcp_offset
        relative=cube[:3,:3].T@link[:3,0]
        yaw=float(np.rad2deg(np.arccos(np.clip(max(abs(relative[0]),abs(relative[1]))/max(np.linalg.norm(relative[:2]),1e-12),0,1))))
        scalar=lambda k:bool(info[k][0])
        return dict(step=int(b.elapsed_steps[0]),tcp_height=float(point[2]-cube[2,3]),xy_error=float(np.linalg.norm(point[:2]-cube[:2,3])),
            yaw_error_deg=yaw,cube_speed=float(b.cube.linear_velocity[0].norm()),cube_angular_speed=float(b.cube.angular_velocity[0].norm()),
            cube_upright_deg=float(np.rad2deg(np.arccos(np.clip(cube[2,2],-1,1)))),
            cube_support_error=float(abs(cube[2,3]-b.task_geometry.table_z-b.task_geometry.cube_half)),
            grip=scalar('grip'),jaw_contact=bool((b.tick_forces[:2,0]>.05).any()),lifted=scalar('lifted'),released=scalar('released'),
            terminal=bool(b.task_terminal[0]),failed=scalar('fail'),forbidden=scalar('forbidden'))

    def begin_takeover(self,state):
        from openreal2sim.simulation.maniskill.so101_pickplace.bounded.recovery import RecoveryExpert
        from openreal2sim.simulation.maniskill.so101_pickplace.collision import prepare_collision_cache
        from openreal2sim.simulation.maniskill.so101_pickplace.recorder import RawBatchRecorder
        b=self.env.unwrapped;before=physical_snapshot(b);sig=snapshot_digest(before)
        # Save policy-only data. No model command is sampled or consumed at this tick.
        super().finish('dagger_takeover')
        cache=prepare_collision_cache(b.agent,ROOT/'assets/planning/so101_physx')
        self.expert=RecoveryExpert(self.env,cache,self.root/'planner',timeout=self.plan['planning_timeout'],workers=self.plan['planning_workers'])
        cube=b.cube.pose.raw_pose[0].cpu().numpy().copy()
        self.expert.takeover(dict(id=self.case['id'],seed=self.args.seed),self.original_home,cube)
        if not np.allclose(self.expert.planners[0].body_tcp.p,self.tcp_offset,atol=1e-6,rtol=0):
            raise RuntimeError('Trigger TCP differs from qualified planner TCP')
        if snapshot_digest(physical_snapshot(b))!=sig:raise RuntimeError('Takeover mutated physical state/history')
        self.takeover=dict(parent_split='train',parent_episode=self.case['parent_episode'],parent_case=self.case['parent_case'],
            parent_dataset=self.plan['parent_dataset'],takeover_step=state['step'],original_home_qpos=self.original_home.tolist(),
            home_preserved=True,state=state,physical_state_sha256=sig,checkpoint=self.plan['checkpoint'],
            checkpoint_sha256=self.plan['checkpoint_sha256'],protocol=str(self.args.dagger_protocol),
            validation_receipts=self.receipts,restore_note='In-place continuation; saved arrays are diagnostic, not a PhysX contact-cache restore.')
        np.savez_compressed(self.root/'takeover_state.npz',**before)
        atomic_json(self.root/'takeover.json',self.takeover)
        self.correction=RawBatchRecorder(self.root/'corrections',1,raw=True,instruction=self.context.instruction)
        case=dict(self.expert.slots[0].case,runtime_config_path=str(self.context.runtime_config_path))
        self.correction.start(0,case,self.observation,self.observed_state[0])
        self.expert_active=True
        print('[DAgger] TAKEOVER '+json.dumps(state),flush=True)

    def action(self,step):
        if self.controlled_stop:return None
        if not self.expert_active:
            state=self.state();decision=decide(state,self.previous,self.trigger);self.previous=state
            if decision=='takeover':self.begin_takeover(state)
            elif decision is not None:
                self.controlled_stop=True;self.stop_reason=decision;return None
            else:return super().action(step)
        b=self.env.unwrapped
        if int(b.elapsed_steps[0])!=step or not np.array_equal(b.agent.robot.get_qpos()[0].cpu().numpy(),self.observed_state[0]):
            raise RuntimeError('Stale expert observation or control clock')
        if not np.array_equal(b.home_qpos[0].cpu().numpy(),self.original_home[:5]):raise RuntimeError('Original home changed')
        action,error=self.expert.advance(0)
        if error or action is None:
            self.controlled_stop=True;self.stop_reason='expert_'+str(error);return None
        self.pending_receipt=copy.deepcopy(self.expert.last_receipt)
        return action

    def step(self,action):
        if not self.expert_active:return super().step(action)
        b=self.env.unwrapped;before=self.observed_state[0].copy();tick=int(b.elapsed_steps[0])
        from .contract import command_digest
        if self.pending_receipt['command_sha256']!=command_digest(action):raise RuntimeError('Unvalidated expert command')
        if self.expert.state_digest()!=self.pending_receipt['snapshot_sha256']:
            raise RuntimeError('Stale expert physical snapshot before execution')
        result=self.env.step(action);obs,_,term,trunc,info=result
        self.observation,self.observed_state=snapshot_policy_observation(self.env,obs)
        self.last_info={k:v[0].item() for k,v in info.items() if hasattr(v,'ndim') and v.ndim==1}
        c=b.agent.controller
        self.correction.append(0,self.observation,before,action,c.applied_action[0].cpu().numpy(),c.clipping_flag[0].cpu().numpy(),
            self.observed_state[0],self.expert.slots[0].stage,self.last_info,term[0],trunc[0],b.cube.pose.raw_pose[0].cpu().numpy(),
            action_source='expert',global_step=tick)
        self.receipts.append(self.pending_receipt);self.pending_receipt=None
        if c.clipping_flag.any():self.controlled_stop=True;self.stop_reason='expert_clipping'
        atomic_json(self.root/'status.json',dict(status='EXPERT',steps=tick+1,takeover_step=self.takeover['takeover_step'],stage=self.expert.slots[0].stage,metrics=self.last_info))
        return result

    def finish(self,reason='boundary',discard=False):
        if self.finished:return
        accepted=False;path=None
        if self.expert_active:
            outcome=dict(success=bool(self.last_info.get('success',False)) and not self.controlled_stop and not discard and not self.failure,
                reason=self.stop_reason or reason,final_info=self.last_info,steps=len(self.correction.records[0]),discarded=discard)
            self.takeover['home_preserved']=bool(np.array_equal(self.env.unwrapped.home_qpos[0].cpu().numpy(),self.original_home[:5]))
            path=Path(self.correction.finish(0,outcome,dict(source='dagger_expert',config_path=str(self.context.runtime_config_path),scene_key=self.context.key,
                plans=[dict(p) for p in self.expert.slots[0].plans]),continuation=self.takeover))
            with np.load(path/'trajectory.npz') as data:
                if outcome['success']:validate_continuation(data,json.loads((path/'metadata.json').read_text()));accepted=True
        else:super().finish(self.stop_reason or reason,discard=discard)
        self.finished=True
        atomic_json(self.root/'dagger_result.json',dict(status='ACCEPTED' if accepted else 'REJECTED',accepted=accepted,
            reason=self.stop_reason or (reason if self.takeover else 'no_intervention'),case=self.case,correction=str(path) if path else None,
            takeover=self.takeover,final_info=self.last_info))

    def close(self):
        error=None
        try:
            super().close()
        except BaseException as exc:
            error=exc
        finally:
            atomic_json(self.root/'status.json',dict(status='FINALIZING',stage='correction_videos',error=str(error) if error else None))
            try:
                if self.expert is not None:self.expert.close()
                if self.correction is not None:self.correction.finalize_lerobot()
            except BaseException as exc:
                error=error or exc
            finally:
                if self.correction is not None:self.correction.close()
        atomic_json(self.root/'status.json',dict(status='FAILED' if error or self.failure else 'COMPLETE',episodes=self.episode,
            error=str(error) if error else self.failure,expert_continuation=self.expert_active))
        if error is not None:raise error
