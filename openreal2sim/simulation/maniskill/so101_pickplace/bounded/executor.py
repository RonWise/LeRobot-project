"""Parallel snapshot planning, synchronous slot FSM barrier, one GPU env.step."""
import argparse,json,time,hashlib,dataclasses,subprocess
from pathlib import Path
from collections import deque
import numpy as np
import torch
import gymnasium as gym
import sapien
from ..env import SO101PickPlaceEnv
from ..config import ROOT,scene_task
from ..collision import planning_urdf
from ..planner import SlotPlanner
from ..recorder import RawBatchRecorder
from .adapter import BoundedBatchExpert
from openreal2sim.learning.so101.dataset_io.jobs import atomic_json
from openreal2sim.simulation.so101_response import expert_response

def plain_info(info,i):return {k:v[i].item() for k,v in info.items() if isinstance(v,torch.Tensor) and v.ndim==1}

def batch_info(info,n):
    """One host transfer per field instead of num_envs scalar GPU transfers."""
    columns={key:value.detach().cpu().tolist() for key,value in info.items()
             if isinstance(value,torch.Tensor) and value.ndim==1}
    return [{key:values[i] for key,values in columns.items()} for i in range(n)]

def run(manifest,out,n=1,raw=False,timeout=5.,injection=None,scene_key=None,lerobot=None,config_path="configs/scenes/s569.yaml",headless=True,instruction=None,planning_workers=8,review_queue=None,on_episode=None,recovery_home=None,gripper_response="ideal"):
    total_started=time.perf_counter()
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    manifest_path=Path(manifest);data=json.loads(manifest_path.read_text());cases=data['cases']
    expert_type = BoundedBatchExpert
    if recovery_home is not None:
        from .recovery import RecoveryExpert
        if n != 1 or len(cases) != 1 or not raw or scene_key is None:
            raise ValueError('Recovery requires a single observed scene and raw frames')
        expert_type = RecoveryExpert
        receipts = []
    (out/'manifest.json').write_bytes(manifest_path.read_bytes())
    if not scene_key:
        raise ValueError("Select a scene key for SO-101 collection")
    cfg, geometry = scene_task(scene_key, config_path)
    cfg["geometry"] = geometry
    instruction = instruction or cfg["task_description"]
    cfg['render_mode']='rgb_array' if headless else 'human'
    (out/'resolved_env_config.json').write_text(json.dumps(cfg,default=lambda v:dataclasses.asdict(v) if dataclasses.is_dataclass(v) else str(v),indent=2)+'\n')
    horizon=geometry.episode_horizon
    env=gym.make('SO101PickPlace-v0',num_envs=n,max_episode_steps=horizon,**cfg);base=env.unwrapped
    obs,info=env.reset(seed=42)
    urdf=ROOT/'assets/planning/so101_physx/so101.urdf'
    if not urdf.exists():raise FileNotFoundError('Qualified cooked collision cache required')
    expert=None;rec=None
    try:
        bounds=base.task_geometry.joint_limits_rad
        if bounds:
            urdf=planning_urdf(urdf,out/'planning_model',bounds)
            bounds=np.asarray(bounds,dtype=float)
        else:
            bounds=None
        expert=expert_type(env,urdf,out/'planning_worker',timeout,injection,workers=planning_workers)
        if bounds is not None:
            np.testing.assert_allclose(expert.planners[0].limits,bounds,rtol=0,atol=1.e-6)
        rec=RawBatchRecorder(out,n,raw,instruction,lerobot=lerobot,review_queue=review_queue)
    except BaseException:
        if expert is not None:expert.close()
        env.close()
        raise
    provenance=dict(scene_key=scene_key,config_path=str(config_path) if scene_key else None,task_geometry=dataclasses.asdict(base.task_geometry),instruction=instruction,backend='tactino + MPlib 0.1.1, bounded CPU pool with synchronous GPU barrier',planning_workers=planning_workers,planning_native_threads=1,planning_deadline_s=timeout,qualification_injection=injection is not None,upstream='68b2063a0de3d3d8a9124de257f14133508f0605',
       manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),horizon=horizon,
       control_hz=base.control_freq,physics_hz=base.sim_freq,gripper_profile=[100,10,.5],calibration='PROVISIONAL',
       planner_seed='No seed API exposed by installed MPlib 0.1.1; all action trajectories retained',
       source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.parent.rglob('*.py')})
    response=expert_response(gripper_response)
    if gripper_response=="lelab":
        provenance.update(response=response.settings(),wrist_profile=base.so101_wrist_profile,
                          jaw_visual_deg=base.jaw_visual_deg)
    next_case=0;outcomes=[];ticks=0;partial_checks=[];stages_seen=set();started=time.perf_counter();step_wall=0.;capture_wall=0.;max_gpu=0.;recording_wall=0.;readback_wall=0.
    profile=dict(reset_wall_s=0.,outcome_persist_wall_s=0.,rgb_readback_wall_s=0.,recording_enqueue_wall_s=0.)
    def reset_slot(i,case):
        nonlocal obs,info
        reset_started=time.perf_counter()
        keep=[j for j in range(n) if j!=i]
        before_q=base.agent.robot.get_qpos()[keep].clone();before_obj=base.cube.pose.raw_pose[keep].clone();before_targets=base.agent.controller._target_qpos[keep].clone();before_hist=base.history.stable[keep].clone();before_home=base.home_qpos[keep].clone()
        obs,info=env.reset(seed=case['seed'],options={'env_idx':torch.tensor([i],device=base.device),'cases':[case]})
        if response.previous is not None:
            response.park([i],base.agent.robot.get_qpos())
        same=bool(torch.equal(before_q,base.agent.robot.get_qpos()[keep]) and torch.equal(before_obj,base.cube.pose.raw_pose[keep]) and torch.equal(before_targets,base.agent.controller._target_qpos[keep]) and torch.equal(before_hist,base.history.stable[keep]) and torch.equal(before_home,base.home_qpos[keep]))
        partial_checks.append(dict(slot=i,case=case['id'],other_slots_unchanged=same))
        if not same:raise RuntimeError('Partial reset changed another slot')
        profile['reset_wall_s']+=time.perf_counter()-reset_started
    def assign(i):
        nonlocal next_case
        if next_case<len(cases):
            case=cases[next_case];next_case+=1;reset_slot(i,case)
            if recovery_home is None:
                expert.start(i,case)
            else:
                home=np.asarray(recovery_home, dtype=np.float32)
                if (home.shape != (6,) or not np.isfinite(home).all() or bounds is None or
                        (home < bounds[:,0]-1.e-6).any() or (home > bounds[:,1]+1.e-6).any()):
                    raise ValueError("Expected the original HOME within the robot envelope")
                base.home_qpos[i].copy_(torch.as_tensor(home[:5], device=base.device))
                expert.takeover(case,home,base.cube.pose.raw_pose[i].cpu().numpy().copy())
            rec.start(i,case,obs,base.agent.robot.get_qpos()[i].cpu().numpy());return True
        if not any(s is not None for j,s in enumerate(expert.slots) if j!=i):
            expert.slots[i]=None;return False
        g=base.task_geometry
        reset_slot(i,dict(id=-1,seed=0,x=g.spawn_xy[0],y=g.spawn_xy[1],yaw=g.spawn_yaw));expert.slots[i]=None;return False
    def finish(i,reason,success=False):
        nonlocal capture_wall
        s=expert.slots[i];steps=len(rec.records[i]);forces=base.episode_forces[:,i].cpu().numpy()
        row=dict(id=s.case['id'],slot=i,success=bool(success),reason=reason,steps=steps,physical_execution_s=steps/20,
             stage=s.stage,completed_stages=s.completed,plans=s.plans,final_info=plain_info(base.get_info(),i),
             substeps=int(base.substeps_total[i]),contact_max={a[0]:float(f) for a,f in zip(base.contact_pairs,forces) if f>.01})
        if recovery_home is not None:
            if len(receipts) != steps:
                raise RuntimeError("Missing recovery command validation")
            atomic_json(out/"recovery.json", dict(home_rad=recovery_home, receipts=receipts))
        tick=time.perf_counter();row['artifact']=rec.finish(i,row,provenance);capture_wall+=time.perf_counter()-tick
        persist_started=time.perf_counter()
        outcomes.append(row);atomic_json(out/'outcomes.json', outcomes)
        if on_episode is not None:on_episode(row)
        profile['outcome_persist_wall_s']+=time.perf_counter()-persist_started
        print('EPISODE',row['id'],'slot',i,'SUCCESS' if success else reason,'steps',steps,flush=True)
        assign(i)
    (out/'outcomes.json').write_text('[]\n')
    viewer=None;cancelled=False
    try:
        for i in range(n):assign(i)
        if not headless:
            viewer=env.render();viewer.paused=False
            print('[Unified] Live planner viewer. Close window to cancel; completed scenes remain open for inspection.',flush=True)
        while any(s is not None for s in expert.slots):
            tick_started=time.perf_counter()
            if viewer is not None and viewer.closed:
                cancelled=True;next_case=len(cases)
                for i in range(n):
                    if expert.slots[i] is not None:finish(i,'viewer_cancelled')
                break
            actions=base.agent.robot.get_qpos().cpu().numpy().copy()
            # Drain one common barrier before any reset/reassignment or env.step.
            # Successful neighbors keep their prepared action during retries.
            pending=[i for i,s in enumerate(expert.slots) if s is not None]
            while pending:
                if recovery_home is not None:
                    # advance() applies RecoveryExpert's additional swept-path collision test.
                    planned={0:expert.advance(0)}
                else:
                    planned=expert.advance_all(pending)
                retry=[]
                for i in pending:
                    action,error=planned[i]
                    if error:
                        finish(i,error)
                        if expert.slots[i] is not None:retry.append(i)
                    else:
                        actions[i]=action
                        if recovery_home is not None:
                            receipts.append(expert.last_receipt)
                pending=retry
            parked=[i for i,s in enumerate(expert.slots) if s is None]
            if parked:actions[parked]=base.agent.robot.get_qpos()[parked].cpu().numpy()
            active=[i for i,s in enumerate(expert.slots) if s is not None]
            if not active:break
            if bounds is not None:
                targets=actions[active]
                if not np.isfinite(targets).all() or np.any((targets<bounds[:,0]-1.e-6)|(targets>bounds[:,1]+1.e-6)):
                    raise ValueError('Expert target outside configured planning bounds')
            stages_seen.add(tuple(s.stage if s else 'PARKED' for s in expert.slots))
            before=base.agent.robot.get_qpos().cpu().numpy().copy();tick=time.perf_counter()
            if gripper_response=="lelab":
                obs,_,term,trunc,info=response.step(env,actions,index=ticks,query=False,wall_s=0.)
            else:
                obs,_,term,trunc,info=env.step(actions)
            step_wall+=time.perf_counter()-tick;ticks+=1
            readback_started=time.perf_counter()
            c=base.agent.controller;after=base.agent.robot.get_qpos().cpu().numpy();applied=c.applied_action.cpu().numpy();clipping=c.clipping_flag.cpu().numpy()
            info_cpu=batch_info(info,n);term_cpu=term.cpu().numpy();trunc_cpu=trunc.cpu().numpy()
            cube_cpu=base.cube.pose.raw_pose.cpu().numpy()
            readback_wall+=time.perf_counter()-readback_started
            recording_started=time.perf_counter()
            frames=rec.readback_frames(obs,active)
            enqueue_started=time.perf_counter()
            profile['rgb_readback_wall_s']+=enqueue_started-recording_started
            for i in active:
                s=expert.slots[i];s.stage_ticks+=1
                rec.append(i,obs,before[i],actions[i],applied[i],clipping[i],after[i],s.stage,info_cpu[i],term_cpu[i],trunc_cpu[i],cube_cpu[i],frames=frames[i])
            recording_finished=time.perf_counter()
            recording_wall+=recording_finished-recording_started
            profile['recording_enqueue_wall_s']+=recording_finished-enqueue_started
            for i in active:
                if bool(term_cpu[i] or trunc_cpu[i]):
                    reason='success' if info_cpu[i]['success'] else ('horizon' if trunc_cpu[i] else 'physics_or_retention')
                    finish(i,reason,info_cpu[i]['success'])
            for i in range(n):
                if expert.slots[i] is None and bool(base.task_terminal[i]):assign(i)
            if viewer is not None:
                env.render()
                time.sleep(max(0.,.05-(time.perf_counter()-tick_started)))
            if ticks%50==0:
                # CUDA driver free/total includes PhysX and renderer allocations.
                free,total=torch.cuda.mem_get_info();max_gpu=max(max_gpu,(total-free)/1024**2)
                print('TICK',ticks,'finished',len(outcomes),'stages',[s.stage if s else 'PARKED' for s in expert.slots],flush=True)
        elapsed=time.perf_counter()-started;plans=[p for o in outcomes for p in o['plans']];successes=sum(o['success'] for o in outcomes)
        summary=dict(status='recorded',cancelled=cancelled,planning_workers=planning_workers,
            planning_pool_startup_s=expert.pool.startup_s,planning_barrier_wall_s=expert.pool.barrier_wall_s,
            planning_barriers=expert.barrier_stats,attempts=len(outcomes),successes=successes,full_success_rate=successes/len(outcomes) if outcomes else 0,
            planning_queries=len(plans),
            native_planning_requests=sum(e["event"]=="request" for e in expert.client.events),
            grasp_candidates_tested=sum(len(p["controller_diag"].get("grasp_selection",{}).get("candidates",[])) for p in plans),ik_success_rate=sum(p['planner_status']=='Success' or p['planner_status'].startswith('RRT Failed') for p in plans)/len(plans) if plans else 0,
            ik_unknown_queries=sum(p['planner_status'].startswith('Planning') for p in plans),
            motion_planning_success_rate=sum(p['success'] for p in plans)/len(plans) if plans else 0,
            grasp_success_rate=sum('CLOSE' in o['completed_stages'] for o in outcomes)/len(outcomes) if outcomes else 0.,
            retention_success_rate=sum(o['final_info']['retained'] for o in outcomes)/len(outcomes) if outcomes else 0.,
            planning_s=sum(p['controller_diag']['planning_s'] for p in plans),
            planning_latency_mean_s=float(np.mean([p['controller_diag']['planning_s'] for p in plans])) if plans else 0.,
            planning_latency_p95_s=float(np.percentile([p['controller_diag']['planning_s'] for p in plans],95)) if plans else 0.,
            physical_execution_mean_s=float(np.mean([o['physical_execution_s'] for o in outcomes])) if outcomes else 0.,
            collection_wall_s=elapsed,wall_s=time.perf_counter()-total_started,env_step_wall_s=step_wall,
            finalization_wall_s=capture_wall,recording_append_wall_s=recording_wall,readback_wall_s=readback_wall,successful_demos_per_min=successes*60/elapsed,native_num_envs=n,batched_env_steps=ticks,
            gpu_device_used_peak_sampled_mib=max_gpu,partial_resets=partial_checks,
            independent_stage_tuples=[list(s) for s in sorted(stages_seen)],provenance=provenance,
            performance_profile=dict(**profile,planning=dict(getattr(expert,'timing',{}))))
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('SUMMARY',successes,'/',len(outcomes),'wall',elapsed,flush=True)
        finalize_started=time.perf_counter()
        summary["lerobot_dataset"] = rec.finalize_lerobot()
        summary['video_and_export_finalize_s']=time.perf_counter()-finalize_started
        summary['wall_s']=time.perf_counter()-total_started
        summary['successful_demos_per_min']=successes*60/summary['wall_s']
        summary['review_finalization']='complete' if rec.owns_review_queue else 'collection_owned'
        summary['review_queue_at_group_end']=rec.review_queue.stats()
        summary['status']='cancelled' if cancelled else ('complete' if rec.owns_review_queue else 'recorded')
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        if viewer is not None and not viewer.closed:
            print('[Unified] Finished. Close the viewer to finalize this run.',flush=True)
            while not viewer.closed:
                viewer.render()
                time.sleep(.02)
        return summary
    except KeyboardInterrupt:
        # Incomplete episodes are never accepted; completed numeric/raw artifacts remain.
        summary=dict(status='cancelled',cancelled=True,attempts=len(outcomes),successes=sum(o['success'] for o in outcomes),
            interrupted_cases=[s.case['id'] for s in expert.slots if s is not None],
            planning_workers=planning_workers,planning_barriers=expert.barrier_stats,
            wall_s=time.perf_counter()-total_started,batched_env_steps=ticks,lerobot_dataset=None)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('[Planner] CANCELLED; partial episodes excluded; summary='+str(out/'summary.json'),flush=True)
        return summary
    finally:
        try:
            rec.close()
        finally:
            expert.close();env.close()
