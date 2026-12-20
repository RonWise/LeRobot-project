"""Independent-slot numeric recording with bounded streaming of both cameras."""
import json,time,copy,math
import yaml
from pathlib import Path
import numpy as np
import torch
from ..scripts.rc5_unified_proxy_artifacts import normalize_video_frame
from openreal2sim.learning.so101.dataset_io.streaming import EpisodeVideoWriter
from openreal2sim.learning.so101.dataset_io.video_queue import VideoEncodingQueue
from .config import INSTRUCTION

class RawBatchRecorder:
    def __init__(self,out,n,raw=False,instruction=INSTRUCTION,lerobot=None,review_queue=None,slot_outputs=None):
        self.lerobot_session = None
        if lerobot is not None and lerobot.lerobot_output:
            from openreal2sim.learning.so101.dataset_io.client import DatasetSession, client_from_args
            self.lerobot_session = DatasetSession(lerobot.lerobot_output, client_from_args(lerobot), lerobot.lerobot_repo_id)
            raw = True
            instruction = lerobot.lerobot_task or instruction
        self.instruction=instruction
        self.out=Path(out);self.n=n;self.raw=raw;self.records=[[] for _ in range(n)]
        self.slot_outputs = [self.out]*n if slot_outputs is None else list(map(Path,slot_outputs))
        if len(self.slot_outputs) != n:
            raise ValueError('One recording root required per environment')
        self.initial=[None]*n;self.wall_start=[None]*n;self.case=[None]*n
        self.owns_review_queue=review_queue is None
        self.review_queue=VideoEncodingQueue() if review_queue is None else review_queue
        self.writers=[None]*n
        self.terminal_frames=[None]*n
    @staticmethod
    def readback_frames(obs,slots):
        """Two host transfers per tick; never reuse across step/reset.

        CPU views are transient. EpisodeVideoWriter.append owns the queued copy.
        Sparse active slots are gathered before transfer, preserving caller order.
        """
        slots=list(slots)
        if not slots:return {}
        if len(set(slots))!=len(slots) or any(i<0 for i in slots):
            raise ValueError('RGB slots must be distinct nonnegative indices')
        frames={i:{} for i in slots}
        for name in ['base_camera','wrist_camera']:
            rgb=obs['sensor_data'][name]['rgb']
            if rgb.ndim!=4 or max(slots)>=rgb.shape[0]:
                raise ValueError('RGB batch shape/slot mismatch')
            if slots!=list(range(rgb.shape[0])):rgb=rgb[slots]
            if isinstance(rgb,torch.Tensor):rgb=rgb.detach().cpu().numpy()
            for j,i in enumerate(slots):frames[i][name]=normalize_video_frame(rgb[j])
        return frames
    def frame(self,slot,obs,frames=None):
        if frames is None:
            frames={name:normalize_video_frame(obs['sensor_data'][name]['rgb'][slot])
                    for name in ['base_camera','wrist_camera']}
        # Encoder and terminal sidecar share one owned, read-only snapshot.
        self.terminal_frames[slot]=self.writers[slot].append(frames)
    def start(self,slot,case,obs,qpos):
        if self.writers[slot] is not None:
            raise RuntimeError('Previous slot recording is still open')
        self.case[slot]=case;self.records[slot]=[];self.initial[slot]=qpos.copy();self.wall_start[slot]=time.perf_counter()
        self.writers[slot]=EpisodeVideoWriter(self.slot_outputs[slot]/f"episode_{case['id']:04d}",raw=self.raw,review_queue=self.review_queue)
        self.frame(slot,obs)
    def append(self,slot,obs,before,command,applied,clipping,after,stage,info,terminated,truncated,cube,*,frames=None,action_source=None,global_step=None):
        self.records[slot].append(dict(measured_state=before.copy(),commanded_action=command.copy(),applied_action=applied.copy(),
            clipping_flag=clipping.copy(),next_measured_state=after.copy(),stage=stage,info=info,
            terminated=bool(terminated),truncated=bool(truncated),cube=cube.tolist(),wall_s=time.perf_counter()-self.wall_start[slot]))
        if action_source is not None:
            self.records[slot][-1].update(action_source=action_source,global_step=global_step)
        self.frame(slot,obs,frames)
    def finish(self,slot,outcome,provenance,*,continuation=None,policy_trace=None):
        case=self.case[slot];out=self.slot_outputs[slot]/f"episode_{case['id']:04d}"
        rows=self.records[slot];T=len(rows)
        arrays={key:np.asarray([r[key] for r in rows],dtype=bool if key=='clipping_flag' else 'float32').reshape(T,6)
                for key in ['measured_state','commanded_action','applied_action','clipping_flag','next_measured_state']}
        arrays.update(timestamp_s=np.arange(T+1,dtype='float64')/20,
                      wall_timestamp_s=np.r_[0.,[r['wall_s'] for r in rows]],
                      terminal_measured_state=arrays['next_measured_state'][-1] if T else self.initial[slot],
                      terminated=np.asarray([r['terminated'] for r in rows],dtype=bool),
                      truncated=np.asarray([r['truncated'] for r in rows],dtype=bool))
        if policy_trace is not None:
            from openreal2sim.simulation.so101_response import timing_fields
            if len(policy_trace) != T:
                raise ValueError('Policy trace and recorded commands differ in length')
            arrays.update(timing_fields(policy_trace, provenance['response']['gripper_response']))
        elif provenance.get('response',{}).get('gripper_response')=='lelab' and continuation is None:
            from openreal2sim.simulation.so101_response import planner_timing_fields
            arrays.update(planner_timing_fields(T,outcome['substeps'],provenance['response']))
        if continuation is not None:
            arrays.update(action_source=np.asarray([r.get('action_source','unknown') for r in rows]),
                          global_step=np.asarray([r['global_step'] for r in rows],dtype=np.int64),requires_continuation_state=True)
        writer=self.writers[slot]
        if writer.frames!=T+1:raise RuntimeError('Raw frames must have T+1 observations')
        print(f"[Recorder] episode={case['id']} finalizing {T+1} streamed frames; queued={writer.queue.qsize()}",flush=True)
        started=time.perf_counter()
        storage=writer.close(wait_review=False)
        for name,frame in self.terminal_frames[slot].items():
            arrays['terminal_'+name]=frame
        # Reuse the legacy replay's embedded bundle convention. Each slot must
        # retain its own placement, not the first case in the GPU batch.
        config_path=case.get('runtime_config_path') or provenance.get('config_path')
        key=provenance.get('scene_key')
        if config_path and key:
            config=copy.deepcopy(yaml.safe_load(Path(config_path).read_text()))
            sim=config['local'][key]['simulation']
            if provenance.get('wrist_profile'):
                from openreal2sim.simulation.so101_wrist import configure_wrist
                configure_wrist(sim, provenance['wrist_profile'])
            if continuation is None:
                obj=sim['object_placements']['blue_cube']
                obj['position']=[case['x'],case['y'],0.]
                obj['spawn_clearance']=.002
                a=case.get('yaw',0.)/2
                obj['orientation']=[math.cos(a),0.,0.,math.sin(a)]
                sim['robot_init_qpos']=self.initial[slot].tolist()
                sim['robot_init_qpos_noise']=0.
                sim['control_mode']='pd_joint_pos'
            request=dict(key=key,task_object_id='blue_cube',task_destination_id=sim.get('target_object_id'),
                         task_type=config['local'][key].get('task_type','pick_and_place'),dense_episode_instruction=self.instruction,
                         runtime_config_path=str(out/'runtime_config.yaml'))
            arrays['embedded_runtime_config_yaml']=yaml.safe_dump(config,sort_keys=False)
            arrays['embedded_runtime_request_json']=json.dumps(request)
            (out/'runtime_config.yaml').write_text(arrays['embedded_runtime_config_yaml'])
            (out/'runtime_request.json').write_text(arrays['embedded_runtime_request_json']+'\n')
        np.savez_compressed(out/'trajectory.npz',**arrays)
        diagnostics=[{k:r[k] for k in ['stage','info','cube','terminated','truncated']} for r in rows]
        (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        metadata=dict(collection_kind='planner',schema='so101_raw_v2',task_instruction=self.instruction,case=case,outcome=outcome,provenance=provenance,
            camera_shapes=storage['shapes'],camera_storage=storage,
            raw_image_preprocessing=('Lossless RGB at native sensor resolution, see camera_storage.format. '
                                     'Only review video may be letterboxed.' if self.raw else 'Review video only.'),
            frame_count=T+1,action_count=T,terminal_observation_index=T,episode_start_timestamp_s=0.,episode_end_timestamp_s=T/20,
            input_contract=['base_camera[t]','wrist_camera[t]','measured_state[t]'],target='commanded_action[t]',
            diagnostic_only=['applied_action','clipping_flag','diagnostics.json'],units='absolute radians; RGB uint8',raw_rgb=self.raw)
        if continuation is not None:
            metadata.update(collection_kind='dagger_expert',continuation=continuation,
                replay_note='Expert continuation from a live state; embedded config preserves original scene/home, not a resettable physical snapshot.')
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        self.writers[slot]=None;self.terminal_frames[slot]=None;self.records[slot]=[]
        print(f"[Recorder] episode={case['id']} saved in {time.perf_counter()-started:.2f}s: {out}",flush=True)
        if self.lerobot_session is not None and outcome['success']:
            self.lerobot_session.add(out)
        return str(out)

    def finalize_lerobot(self):
        if self.owns_review_queue:
            self.review_queue.close()
        if self.lerobot_session is not None:
            return self.lerobot_session.close()


    def close(self):
        """Stop encoders on cancellation/error; incomplete episodes stay unqualified."""
        for writer in self.writers:
            if writer is not None:
                writer.abort()
        self.writers=[None]*self.n
        self.terminal_frames=[None]*self.n
        if self.owns_review_queue:
            self.review_queue.abort()
