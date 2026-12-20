"""Instrument the official LeRobot 0.4.4 record_loop, never replace motor I/O."""
from contextlib import ExitStack
from pathlib import Path
import json, random, time, sys
from unittest.mock import patch
import numpy as np
from ..contract import JOINTS
from .limits import MotionFeedback, PolicyClip, TrackingStop
from .core import policy_delay, fixed_target, home_error, require_settled_home
from .core import CameraTimingError, validate_camera_times
from .core import Boundary, command_gate, StopRequested, TimeLimitReached, validate_camera_snapshot, write, read, digest, require_home, policy_target, home_plan, check_home_positions


def check_plan_age(now, source, index, config):
 """Separate the scheduled time of each action from unscheduled inference/I/O delay."""
 age = now - source
 allowance = index / config.get('fps',20) + policy_delay(config)
 if not np.isfinite(age) or age<0 or age>allowance:
  raise ValueError(f'stale policy chunk: index={index}, age={age:.3f}s, allowed={allowance:.3f}s')
 return age


def canonical_observation(frame,task):
 from ..policy_io import tensor_observation
 return tensor_observation({'observation.images.front':np.asarray(frame['observation.images.front'])[None],
  'observation.images.wrist':np.asarray(frame['observation.images.wrist'])[None],
  'observation.state':np.asarray(frame['observation.state'],np.float32)[None],'task':[task]})

class SafeSend:
 def __init__(self,send,stopped,age,bounds,max_age):self.send,self.stopped,self.age,self.bounds,self.max_age=send,stopped,age,bounds,max_age
 def __call__(self,values):
  values=command_gate(values,self.bounds,age=self.age(),max_age=self.max_age,stopped=self.stopped())
  return self.send(values)


def check_action_steps(value):
 if type(value) is not int or not 1 <= value <= 50:
  raise ValueError('SmolVLA requires 1 <= action_steps <= 50')
 return value


def verify_checkpoint(path,files):
 """Check weights and both processors before loading anything for physical control."""
 for name,info in files.items():
  if digest(path/name)!=info['sha256']:raise ValueError('checkpoint/processor changed: '+name)
 contract=read(path/'so101_policy_contract.json')
 if contract['fps']!=20:raise ValueError('Expected 20 Hz SO-101 checkpoint')
 for field,rep in [('state','measured_joint_position'),('action','absolute_joint_position_target')]:
  spec=contract[field]
  if spec['names']!=JOINTS or spec['units']!=['rad']*6 or spec['representation']!=rep:
   raise ValueError('Expected SO-101 joint radians: '+field)
 cfg=read(path/'config.json')
 if (cfg['type']!='smolvla' or cfg['chunk_size']!=50 or cfg['n_obs_steps']!=1
     or cfg['input_features']['observation.state']['shape']!=[6]
     or cfg['output_features']['action']['shape']!=[6]):
  raise ValueError('Expected SmolVLA with H=50 and six joints')
 check_action_steps(cfg['n_action_steps'])
 for name in ('policy_preprocessor.json','policy_postprocessor.json'):
  steps=read(path/name)['steps']
  if any(s['state_file'] not in files for s in steps if s.get('state_file')):
   raise ValueError('Unverified processor state: '+name)
  if name=='policy_preprocessor.json':
   renames=[s['config']['rename_map'] for s in steps if s['registry_name']=='rename_observations_processor']
   expected={'observation.images.front':'observation.images.camera1','observation.images.wrist':'observation.images.camera2'}
   if renames!=[expected] or not set(expected.values())<=cfg['input_features'].keys():
    raise ValueError('Expected front and wrist camera mapping')


def load_model(bundle,model,*,checkpoint=None,action_steps=None):
 import torch
 from lerobot.configs.policies import PreTrainedConfig
 from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
 from lerobot.policies.factory import make_pre_post_processors
 root=Path(bundle);settings=read(root/'configs/robot/models.json')
 entry=checkpoint if checkpoint is not None else settings['models'][model]
 p=root/entry['checkpoint'];vlm=root/settings['vlm']
 verify_checkpoint(p,entry['files'])
 if not torch.cuda.is_available():raise RuntimeError('CUDA required for the frozen laboratory inference profile')
 cfg=PreTrainedConfig.from_pretrained(p)
 if action_steps is not None:cfg.n_action_steps=check_action_steps(action_steps)
 elif cfg.n_action_steps!=20:raise ValueError('checkpoint H/K/observation mismatch')
 cfg.vlm_model_name=str(vlm.resolve());cfg.device='cuda';cfg.pretrained_path=p
 policy=SmolVLAPolicy.from_pretrained(p,config=cfg,strict=True).to('cuda').eval()
 if policy.config.n_action_steps!=(action_steps if action_steps is not None else 20):
  raise ValueError('SmolVLA did not apply the requested action_steps')
 pre,post=make_pre_post_processors(policy.config,pretrained_path=p,preprocessor_overrides={
  'device_processor':{'device':'cuda'},'tokenizer_processor':{'tokenizer_name':str(vlm.resolve())}})
 return policy,pre,post

def warmup_policy(root,policy,pre,post,task):
 import torch
 with np.load(Path(root)/'data/expert.npz',allow_pickle=False) as data:
  frame={'observation.images.front':data['terminal_base_camera'],
         'observation.images.wrist':data['terminal_wrist_camera'],
         'observation.state':data['terminal_measured_state']}
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  policy.select_action(pre(canonical_observation(frame,task)))
 policy.reset();pre.reset();post.reset()

def probe_video(c,out=None):
 """Open both real encoder sessions before allowing hardware commands."""
 import av,io
 from contextlib import ExitStack
 from fractions import Fraction
 result={};codec=c.get('video_codec','h264_nvenc')
 with ExitStack() as stack:
  streams=[]
  for name,cam in c['cameras'].items():
   buffer=io.BytesIO();container=av.open(buffer,'w',format='mp4');stack.callback(container.close)
   stream=container.add_stream(codec,rate=20);stream.width=cam['width'];stream.height=cam['height'];stream.pix_fmt='yuv420p';stream.gop_size=40
   stream.options={'rc':'constqp','qp':'18','preset':'p4'} if codec=='h264_nvenc' else {'crf':'18'}
   stream.codec_context.open();streams.append((name,buffer,container,stream,cam))
  for name,buffer,container,stream,cam in streams:
   for idx in range(3):
    frame=av.VideoFrame.from_ndarray(np.full((cam['height'],cam['width'],3),idx*40,np.uint8),format='rgb24');frame.pts=idx;frame.time_base=Fraction(1,20)
    for packet in stream.encode(frame):container.mux(packet)
   for packet in stream.encode():container.mux(packet)
   container.close();data=buffer.getvalue()
   with av.open(io.BytesIO(data)) as decoded:frames=list(decoded.decode(video=0))
   if len(frames)!=3:raise ValueError('video encoder roundtrip failed')
   result[name]={'codec':codec,'bytes':len(data),'decoded_frames':len(frames),'shape':[cam['height'],cam['width'],3]}
   if out is not None:(Path(out)/(name+'.mp4')).write_bytes(data)
 return result

class Predictor:
 def __init__(self,policy,pre,post,out,sink,*,lens=None,save_queries=False):
  self.k=check_action_steps(getattr(policy.config,'n_action_steps',20))
  self.saved_inputs={} if save_queries else None
  self.first_images={}
  self.lens=lens
  self.policy,self.pre,self.post=policy,pre,post;self.out=Path(out);self.sink=sink;self.step=0;self.query_time=None;self.latencies=[]
  self.original=policy._get_action_chunk
  def chunk(batch,*a,**kw):
   if self.step%self.k:raise ValueError('SmolVLA refreshed its action queue before the K boundary')
   self.last_query=self.step
   pred=self.original(batch,*a,**kw)
   full=post(pred.clone()).detach().float().cpu().numpy()
   if full.shape!=(1,50,6) or not np.isfinite(full).all():raise ValueError('invalid full chunk')
   np.savez_compressed(self.out/f'chunk_{self.step:06d}.npz',normalized=pred.detach().float().cpu().numpy(),absolute_rad=full,query_step=self.step)
   if self.step==0:
    # Snapshot tensors now, defer PNG compression and disk I/O until after hold.
    for name in ['camera1','camera2']:
     self.first_images[name+'_pre_model']=batch['observation.images.'+name][0].detach().float().cpu().numpy().copy()
    images,_=policy.prepare_images(batch)
    for i,img in enumerate(images):
     self.first_images[f'camera{i+1}_encoder_input']=img.detach().float().cpu().numpy().copy()
   return pred
  self.last_query=None
  self.hook=chunk
 def __enter__(self):self.policy._get_action_chunk=self.hook;return self
 def __exit__(self,*args):self.policy._get_action_chunk=self.original
 def save_inputs(self):
  # Called only after final hold and video finalization, outside the control loop.
  for name,x in self.first_images.items():
   np.save(self.out/(name+'.npy'),x)
   if name.endswith('_pre_model'):
    from PIL import Image
    Image.fromarray(np.clip(x.transpose(1,2,0)*255,0,255).astype('uint8')).save(self.out/(name+'.png'))
  self.first_images.clear()
  if self.saved_inputs is not None:
   for step,frame in self.saved_inputs.items():
    np.savez(self.out/f'input_{step:06d}.npz',**frame)
   self.saved_inputs.clear()

 def predict(self,observation,**kwargs):
  import torch
  index=self.step%self.k
  query=index==0;start=time.perf_counter()
  lens_s=0.
  # Only the first frame of each executed block is used for policy inference.
  if self.lens is not None and query:
   observation=self.lens.apply(observation,prefix='observation.images.',save_raw=self.out if self.step==0 else None)
   lens_s=time.perf_counter()-start
  if self.saved_inputs is not None and query and 0<self.step<=5*self.k:
   # The first model input is already stored losslessly by the chunk hook.
   # Copy post-lens frames before the camera threads can recycle their buffers.
   self.saved_inputs[self.step]=dict(state=np.array(observation['observation.state'],dtype=np.float32,copy=True),
    front=observation['observation.images.front'].copy(),wrist=observation['observation.images.wrist'].copy())
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   # Same contiguous NCHW and checkpoint processors as the qualified viewer.
   batch=self.pre(canonical_observation(observation,kwargs['task']))
   action=self.post(self.policy.select_action(batch))
  if self.last_query!=self.step-index:
   raise ValueError('SmolVLA action queue and expected query step differ')
  result=action.detach().float().cpu();elapsed=time.perf_counter()-start
  if query:self.latencies.append(elapsed)
  self.sink.emit('policy_action',step=self.step,query=query,query_step=self.step-index,chunk_index=index,
   inference_s=elapsed,lens_s=lens_s,action_rad=result.numpy(),host_control='synchronous; real robot holds last target during inference')
  self.step+=1
  return result

def features(c):
 from ..contract import JOINTS
 names=[n+'.pos' for n in JOINTS]
 d={k:{'dtype':'float32','shape':(6,),'names':names} for k in ['observation.state','action']}
 for name,cam in c['cameras'].items():d['observation.images.'+name]={'dtype':'video','shape':(cam['height'],cam['width'],3),'names':['height','width','channels']}
 return d

def make_robot(c,session,boundary):
 from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
 from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
 r=c['robot'];cal=Path(r['calibration_dir'])
 if not cal.is_absolute():cal=Path(session)/cal
 actual=json.loads((cal/(r['id']+'.json')).read_text())
 if actual!=boundary.mapping.profile['follower_calibration']:raise ValueError('calibration differs from training coordinates; do not silently recalibrate')
 cams={k:OpenCVCameraConfig(**{**v,'color_mode':v['color_mode'].lower()}) for k,v in c['cameras'].items()}
 return SO101Follower(SO101FollowerConfig(port=r['port'],id=r['id'],calibration_dir=cal,cameras=cams,use_degrees=True,
  disable_torque_on_disconnect=False,max_relative_target=c.get('max_relative_target') or None))

def wait_for_camera_pair(cameras, discarded, c, *, started, deadline, stop):
    """Wait for OpenCV producers to advance without touching the bus or consuming events."""
    # LeRobot read_latest() peeks at the buffer. Its new_frame_event can already
    # be set for the discarded image. Only the producer timestamp proves progress.
    buffered = {name: cam for name, cam in cameras.items() if hasattr(cam, "new_frame_event")}
    while True:
        if stop():
            raise StopRequested("stop before camera retry")
        stamps = {}
        for name, cam in buffered.items():
            with cam.frame_lock:
                stamps[name] = cam.latest_timestamp
        now = time.perf_counter()
        if now >= deadline:
            frozen = [name for name, stamp in stamps.items() if stamp is None or stamp <= discarded[name]]
            detail = "Без обновления " + ", ".join(frozen) if frozen else "Пара не подтверждена"
            raise CameraTimingError(f"Истекло время ожидания кадров ({(now-started)*1000:.0f} мс). {detail}")
        # Synchronous cameras acquire on read. Validate the actual images of
        # both kinds of camera again after the single full observation below.
        if not buffered:
            return
        if all(stamp is not None and stamp > discarded[k] for k, stamp in stamps.items()):
            try:
                validate_camera_times(stamps, now, c)
            except CameraTimingError:
                pass
            else:
                return
        time.sleep(min(.005, deadline-now))


def camera_observation(robot, c):
    """Validate the actual paired frames received from the HF camera threads."""
    from openreal2sim.learning.so101.lab_toolkit.recorder import TimestampLock

    with ExitStack() as stack:
        locks = {}
        for name, camera in robot.cameras.items():
            lock = locks[name] = TimestampLock(camera.frame_lock, camera)
            stack.enter_context(patch.object(camera, "frame_lock", lock))
        obs = robot.get_observation()
        stamps = {}
        for name, lock in locks.items():
            frame, stamps[name] = lock.local.snapshot
            if obs[name] is not frame:
                raise RuntimeError("Unexpected LeRobot camera snapshot")
        validate_camera_snapshot({k: obs[k] for k in locks}, stamps, time.perf_counter(), c)
        return obs, stamps


def connect(robot,*,armed,c,sink,stop=lambda:False,boundary=None):
 # Explicit stock handshake and calibration comparison, no automatic calibrate().
 robot._visit_armed=False
 robot._arming_failure=None
 robot._final_hold=None
 robot.bus.connect()
 if not robot.is_calibrated:raise ValueError('motor calibration readback mismatch')
 for cam in robot.cameras.values():cam.connect()
 if armed:configure_hold(robot,c,sink,stop,boundary=boundary)
 sink.emit('connected',armed=armed,automatic_calibration=False)


def configure_hold(robot,c,sink,stop,verify=None,*,boundary):
 # LeRobot 0.4.4 requests enable in finally, even after a configuration error.
 # Defer that request until configure returns normally and all goals match.
 phase='configure'
 robot._visit_armed=False
 robot._arming_failure=None
 pending=[]
 details={}
 def defer(*a,**kw):
  pending.append((a,kw))
 try:
  if boundary is None:raise ValueError('Missing follower mapping')
  if stop():raise StopRequested('stop before configuration')
  with patch.object(robot.bus,'enable_torque',defer):
   robot.configure()
  if len(pending)!=1:raise RuntimeError('Expected exactly one deferred enable request')
  args,kwargs=pending[0]
  phase='read_position'
  stamp=time.perf_counter()
  q=robot.bus.sync_read('Present_Position')
  if set(q)!=set(JOINTS):raise ValueError('Incomplete encoder readings')
  measured=np.array([q[n] for n in JOINTS],float)
  phase='verify_position'
  if verify is not None:verify(measured)
  def fresh():
   command_gate(measured,c['absolute_limits_native'],age=time.perf_counter()-stamp,
                max_age=min(c['max_action_age_s'],.1),stopped=stop())
  fresh()
  ticks=boundary.mapping.driver_command(measured)[1]['encoder_ticks']
  expected={n:int(v) for n,v in zip(JOINTS,ticks)}
  details['expected_ticks']=expected
  phase='write_hold'
  robot.bus.sync_write('Goal_Position',q)
  phase='verify_goal'
  fresh()
  actual=robot.bus.sync_read('Goal_Position',normalize=False)
  details['goal_ticks']=actual
  if actual!=expected:raise ValueError(f'Hold goal readback mismatch: {actual} vs {expected}')
  phase='before_enable'
  fresh()
  phase='enable_torque'
  result=robot.bus.enable_torque(*args,**kwargs)
  robot._visit_armed=True
  phase='enabled'
  sink.emit('arming_hold',native=q,**details)
  return result
 except BaseException as exc:
  report=dict(status='HOLD_UNCONFIRMED',phase=phase,error=repr(exc),
              enable_requested=phase in ('enable_torque','enabled'),**details)
  robot._arming_failure=report
  print(f'Удержание НЕ подтверждено ({phase}). Проверьте опору и состояние приводов на месте.',file=sys.stderr,flush=True)
  sink.emit('arming_interrupted',**report)
  raise


def require_teleop_match(measured,leader,c,sink):
 # Compare absolute native coordinates before setup and at the first driver write.
 q=np.asarray(measured,float)
 target=np.asarray(leader,float)
 tolerance=np.array([np.degrees(c['home_tolerance_rad'])]*5+[c['home_gripper_tolerance_percent']])
 if q.shape!=(6,) or target.shape!=(6,) or not np.isfinite([q,target,tolerance]).all() or np.any(tolerance<=0):
  raise ValueError('Invalid teleop start readings or tolerances')
 delta=target-q
 outside=np.abs(delta)>tolerance
 sink.emit('teleop_alignment',delta_native=delta,tolerance_native=tolerance,aligned=not outside.any())
 if outside.any():
  raise StopRequested('Совместите позы рук. Ведущая минус ведомая (градусы, захват в п.п.): '
                      +str(dict(zip(JOINTS,delta.round(3).tolist()))))



def send_checked(robot,b,action,c,stamp,max_age,stop,*,exact=False,before_write=None,send=None):
 """Gate the final goal after any internal LeRobot position read."""
 write_goal=robot.bus.sync_write
 expected=b.vector(action)
 def checked_write(register,values,*args,**kwargs):
  if before_write:before_write()
  if register!='Goal_Position' or set(values)!=set(b.names):
   raise ValueError('Unexpected follower register or joint set')
  cmd=[values[name] for name in b.names]
  if exact and not np.allclose(cmd,expected,atol=1e-8,rtol=0):
   raise ValueError('Unexpected driver clipping during diagnostic or HOME')
  command_gate(cmd,c['absolute_limits_native'],age=time.perf_counter()-stamp,max_age=max_age,stopped=stop())
  return write_goal(register,values,*args,**kwargs)
 with patch.object(robot.bus,'sync_write',checked_write):
  return (send or robot.send_action)(action)


def move_home(robot,b,c,urdf,target,sink,stop,*,feedback=False,route=None):
 """Start only from fresh encoder readings. Keep all six targets synchronized."""
 period=1/c['fps']
 age_limit=min(c['max_action_age_s'],2*period)
 def measure():
  if stop():raise StopRequested('stop before HOME measurement')
  stamp=time.perf_counter()
  raw=robot.bus.sync_read('Present_Position')
  q=np.asarray([raw[name] for name in b.names],float)
  command_gate(q,c['absolute_limits_native'],age=time.perf_counter()-stamp,max_age=age_limit,stopped=stop())
  check_home_positions(b,c,urdf,q)
  return q,stamp
 # Validate before configure (which briefly disables torque), at re-enable,
 # and immediately afterwards. Never replay a preview or a stale start.
 start,_=measure()
 if route is not None and not feedback:raise ValueError("A HOME route requires feedback")
 plan=home_plan if route is None else route.plan
 _,tracking,tolerance=plan(b,c,urdf,start,target)
 def verify(q):
  if route is None:
   _,limits,_=home_plan(b,c,urdf,q,target)
  else:
   check_home_positions(b,c,urdf,q)
   route.verify_start(q,tolerance)
   limits=tracking
  if feedback:
   from .home_feedback import envelope
   envelope(b,c,urdf,q,target,limits,route=route)
 if feedback:verify(start)
 configure_hold(robot,c,sink,stop,verify,boundary=b)
 start,_=measure()
 path,tracking,tolerance=plan(b,c,urdf,start,target)
 if route is not None:sink.emit("home_route",**route.clearance)
 sink.emit('home_start',native=start,target=target,steps=len(path),feedback=feedback)
 if feedback:
  from .home_feedback import drive
  def read_goal():
   raw=robot.bus.sync_read('Goal_Position',normalize=False)
   return np.array([raw[name] for name in b.names])
  def send(goal,measured,stamp,index,stage):
   sent=b.vector(send_checked(robot,b,b.action(goal),c,stamp,age_limit,stop,exact=True))
   sink.emit('home_step',step=index,stage=stage,measured=measured,requested=goal,sent=sent)
   if not np.allclose(sent,goal,atol=1e-8,rtol=0):raise ValueError('Unexpected driver clipping during HOME')
  return drive(b,c,urdf,start,target,path,tracking,tolerance,measure,send,read_goal,sink,stop,route=route)
 deadline=time.perf_counter()+2*len(path)*period+2
 for i,goal in enumerate(path):
  measured,stamp=measure()
  if time.perf_counter()>=deadline:raise TimeoutError('HOME motion timed out')
  if np.any(np.abs(goal-measured)>tracking):
   raise ValueError('HOME tracking error exceeds limit')
  command_gate(goal,c['absolute_limits_native'],age=time.perf_counter()-stamp,max_age=age_limit,stopped=stop())
  sent=b.vector(send_checked(robot,b,b.action(goal),c,stamp,age_limit,stop,exact=True))
  sink.emit('home_step',step=i,measured=measured,requested=goal,sent=sent)
  if not np.allclose(sent,goal,atol=1e-8,rtol=0):raise ValueError('Unexpected driver clipping during HOME')
  time.sleep(period)
 # A successful write is not evidence that the hardware reached the target.
 stable=0
 deadline=time.perf_counter()+2
 while time.perf_counter()<deadline:
  measured,_=measure()
  error=measured-target
  sink.emit('home_settle',measured=measured,error=error)
  if np.any(np.abs(error)>tracking):raise ValueError('HOME tracking error during settle')
  stable=stable+1 if np.all(np.abs(error)<=tolerance) else 0
  if stable>=5:
   require_home(b,measured,c)
   return start,measured,len(path)
  time.sleep(period)
 raise TimeoutError('HOME did not settle within tolerance')


def hold_measured(robot, config, sink, event, *, verify=False):
 """One short read window. Never resend a write whose result is unknown."""
 report=dict(status='READ_FAILED',reads=0,write_attempted=False,error=None)
 robot._final_hold=report
 stamp=time.perf_counter()
 limit=min(config['max_action_age_s'],.1) if config else .1
 def read_position():
  report['reads']+=1
  q=robot.bus.sync_read('Present_Position')
  if config:
   command_gate([q[n] for n in JOINTS],config['absolute_limits_native'],
                age=time.perf_counter()-stamp,max_age=limit,stopped=False)
  return q
 try:
  try:q=read_position()
  except (ConnectionError,TimeoutError) as first:
   if time.perf_counter()-stamp>=limit:raise
   report['first_read_error']=repr(first)
   q=read_position()
  report.update(write_attempted=True,status='WRITE_UNCERTAIN')
  robot.bus.sync_write('Goal_Position',q)
  report['status']='SENT'
  details={'native':q}
  if verify:
   report['status']='POST_READ_FAILED'
   time.sleep(.05)
   stamp=time.perf_counter()
   details['post_hold_native']=read_position()
   report['status']='READ_BACK'
  sink.emit(event,**details,hold=report)
 except Exception as exc:
  report['error']=repr(exc)
  print(f"Удержание не подтверждено ({report['status']}). {exc}",file=sys.stderr,flush=True)
  sink.emit('final_hold_error' if event=='final_hold' else 'hold_failed',error=report['error'],hold=report)
 return report


def cleanup(robot,armed,sink,*,hold_config=None,verify_hold=False):
 # No late retries after video finalization or a possibly successful write.
 if robot.bus.is_connected:
  if armed and getattr(robot,'_visit_armed',False) and getattr(robot,'_final_hold',None) is None:
   hold_measured(robot,hold_config,sink,'stop_hold',verify=verify_hold)
  try:robot.bus.disconnect(disable_torque=False)
  except Exception as e:sink.emit('disconnect_failed',error=repr(e))
 for cam in robot.cameras.values():
  try:
   if cam.is_connected:cam.disconnect()
  except Exception as e:sink.emit('camera_disconnect_failed',error=repr(e))


def run_loop(robot,c,boundary,out,*,policy=None,pre=None,post=None,teleop=None,seconds=120,stop=None,seed=0,send=True,prepared=False,start_profile=None,lens=None,save_queries=False,retry_camera_skew=False,start_check=None):
 """One attempt, official dataset and loop. Save unsuccessful/aborted attempts too."""
 import torch
 from lerobot.scripts import lerobot_record as official
 from lerobot.datasets.lerobot_dataset import LeRobotDataset
 from ..lab_toolkit.recorder import Sink,TimestampLock
 from ..contract import JOINTS
 # Live S, R and SR share one physical start. Model weights stay independent.
 target_home=(fixed_target(boundary,start_profile) if start_profile is not None
              and len(start_profile['qpos_rad'])==1 else None)
 if start_check is not None and target_home is None:raise ValueError('HOME check requires a fixed training start')
 out=Path(out)
 if prepared:
  if read(out/'status.json')['status']!='PREPARING' or not (out/'attempt.json').is_file():raise ValueError('attempt not reserved or already started')
 else:out.mkdir(parents=True,exist_ok=False)
 sink=Sink(out/'telemetry.jsonl');dataset=None;count=0;current={};status='RUNNING';error=None;recording_corrupted=False
 stop=stop or (lambda:False)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 events={'exit_early':False,'stop_recording':False,'rerecord_episode':False}
 write(out/'status.json',{'status':status,'frames':0,'physical_commands_enabled':send})
 predictor=Predictor(policy,pre,post,out,sink,lens=lens,save_queries=save_queries) if policy is not None else None
 clipper=PolicyClip(boundary,c) if predictor and c.get('policy_limit_mode')=='clip' else None
 feedback=MotionFeedback(c,sink,boundary) if send else None
 def check_first_start(values,stage):
  if count or start_profile is None:return
  if target_home is not None:
   report=home_error(values,target_home,c)
   current[stage]=report
   # A verified alignment checks all six axes and drift since the return.
   # The static precision report is still recorded, but is not a second gate.
   if start_check is None:require_settled_home(report,stage)
   else:start_check(values,target_home,stage)
  if send:require_home(boundary,values,c)
 last_retry=None
 last_pair_retry=None
 query_source=None
 t0=time.perf_counter();control_start=None;control_end=None;control_unix=None
 try:
  dataset=LeRobotDataset.create('local/eval_'+out.name,fps=20,root=out/'lerobot',robot_type='so101_follower',features=features(c),
   use_videos=True,vcodec=c.get('video_codec','h264_nvenc'),streaming_encoding=True,encoder_threads=2,encoder_queue_maxsize=8,image_writer_processes=0,image_writer_threads=0)
  dataset._streaming_encoder.crf=18
  dataset._streaming_encoder.g=40
  with ExitStack() as stack:
   if hasattr(robot.bus,'_sync_write'):
    original_write=robot.bus._sync_write
    def sdk_write(*a,**kw):
     current.setdefault('sdk_writes',[]).append({'args':a,'kwargs':kw,'time_s':time.perf_counter()})
     return original_write(*a,**kw)
    stack.enter_context(patch.object(robot.bus,'_sync_write',sdk_write))
   for name,cam in robot.cameras.items():
    lock=TimestampLock(cam.frame_lock,cam);stack.enter_context(patch.object(cam,'frame_lock',lock));original=cam.read_latest
    def readcam(*a,_lock=lock,_fn=original,_name=name,**kw):
     value=_fn(*a,**kw);frame,timestamp=_lock.local.snapshot
     if value is not frame:raise RuntimeError('camera snapshot API changed')
     current.setdefault('camera_receive_s',{})[_name]=timestamp
     return value
    stack.enter_context(patch.object(cam,'read_latest',readcam))
   original_obs=robot.get_observation
   def read_observation():
    nonlocal last_retry
    try:
     return original_obs()
    except ConnectionError as exc:
     # The pinned SO101Follower reads position first, before either camera.
     # Retry only this read-only observation, never a command or a whole frame.
     missing=(str(exc).startswith("Failed to sync read 'Present_Position' ") and
              str(exc).endswith('[TxRxResult] There is no status packet!'))
     # A later isolated loss may recover after a clean frame. A burst, a
     # second loss during the retry or a failed write still ends this run.
     if policy is None or last_retry in (count-1,count) or not missing or 'camera_receive_s' in current:raise
     if stop():raise StopRequested('operator stop before position retry') from exc
     now=time.perf_counter()
     if now-control_start>=seconds:raise TimeLimitReached('control horizon ended before position retry') from exc
     if now-current['read_start_s']>=c['max_action_age_s']:raise
     last_retry=count
     current['position_retry']=True
     sink.emit('position_retry',frame_index=count,elapsed_s=now-current['read_start_s'],
               after_camera_retry=last_pair_retry==count,error=repr(exc))
     return original_obs()
   def snapshot():
    obs=read_observation()
    current['read_done_s']=time.perf_counter()
    current['native_state']=boundary.vector(obs).tolist()
    validate_camera_snapshot({k:obs[k] for k in c['cameras']},current['camera_receive_s'],current['read_done_s'],c)
    return obs
   def observe():
    nonlocal last_pair_retry,query_source
    current.clear()
    if stop():raise StopRequested('operator stop')
    current['read_start_s']=time.perf_counter()
    try:
     obs=snapshot()
    except CameraTimingError as exc:
     if not retry_camera_skew or last_pair_retry==count-1 or last_retry==count:raise
     stamps=current['camera_receive_s']
     started=current['read_done_s']
     deadline=min(started+c['max_camera_age_s'],current['read_start_s']+c['max_action_age_s'],control_start+seconds)
     last_pair_retry=count
     sink.emit('camera_pair_retry',frame_index=count,discarded=stamps,reason=str(exc))
     wait_for_camera_pair(robot.cameras,stamps,c,started=started,deadline=deadline,stop=stop)
     current['camera_wait_s']=time.perf_counter()-started
     for key in ('camera_receive_s','native_state','read_done_s'):current.pop(key)
     obs=snapshot()
     if any(current['camera_receive_s'][k]<=stamp for k,stamp in stamps.items()):
      raise CameraTimingError('Повторное чтение вернуло прежний кадр')
    command_gate(current['native_state'],c['absolute_limits_native'],age=current['read_done_s']-current['read_start_s'],
                 max_age=c['max_action_age_s'],stopped=stop())
    if predictor and count%predictor.k==0:
     query_source=(current['read_done_s'],min(current['camera_receive_s'].values()))
    check_first_start(current['native_state'],'home_at_input')
    return obs
   stack.enter_context(patch.object(robot,'get_observation',observe))
   original_send=robot.send_action
   def send_action(action):
    current['driver_requested']=action;current['send_start_s']=time.perf_counter()
    vector=boundary.vector(action)
    if time.perf_counter()-control_start>=seconds:raise TimeLimitReached('control horizon ended before command')
    command_gate(vector,c['absolute_limits_native'],age=time.perf_counter()-current['read_start_s'],max_age=c['max_action_age_s'],stopped=stop())
    # Recheck current readback before driver; never use stale simulated state.
    q=robot.bus.sync_read('Present_Position');current['pre_send_native']=q
    def fresh():
     now=time.perf_counter()
     if now-control_start>=seconds:raise TimeLimitReached('control horizon ended before write')
     command_gate([q[n] for n in JOINTS],c['absolute_limits_native'],age=now-current['read_start_s'],
                  max_age=c['max_action_age_s'],stopped=stop())
     if predictor:
      index=count%predictor.k
      current['query_observation_age_s']=check_plan_age(now,query_source[0],index,c)
      current['policy_delay_s']=current['query_observation_age_s']-index/c.get('fps',20)
      current['query_camera_age_s']=now-query_source[1]
      current['frame_age_s']=now-current['read_start_s']
    fresh()
    if send:
     actual=[q[n] for n in JOINTS]
     feedback.check(actual,time.perf_counter())
    if send and count==0:
     check_first_start(actual,'home_before_write')
     if teleop is not None:require_teleop_match(actual,vector,c,sink)
    if send:
     result=send_checked(robot,boundary,action,c,current['read_start_s'],c['max_action_age_s'],stop,before_write=fresh,send=original_send)
     feedback.sent(boundary.vector(result),actual,time.perf_counter())
    else:result=action.copy()
    if clipper:
     clipper.accepted()
     if 'saturation_warning' in current:
      print(f"[Lab] SATURATION_WARNING {current['saturation_warning']['axes']}. Цели в пределах, запись продолжается.",flush=True)
    current['sent_action']=result if send else None;current['dry_target']=result if not send else None
    current['send_done_s']=time.perf_counter();current['clipping']={k:result[k]!=action[k] for k in action}
    return result
   stack.enter_context(patch.object(robot,'send_action',send_action))
   original_add=dataset.add_frame
   def add(frame,*a,**k):
    nonlocal count,recording_corrupted
    try:result=original_add(frame,*a,**k)
    except BaseException:
     recording_corrupted=True
     raise
    sink.emit('frame',frame_index=count,relative_wall_s=time.perf_counter()-t0,**current,model_state=frame['observation.state'],requested_action_rad=frame['action'])
    current.clear()
    count+=1
    if count%20==0:
     write(out/'status.json',{'status':'RUNNING','frames':count,'wall_s':time.perf_counter()-t0});print(f'[Lab] frames={count} wall={time.perf_counter()-t0:.1f}s',flush=True)
    return result
   stack.enter_context(patch.object(dataset,'add_frame',add))
   def obs_processor(obs):return {**obs,**boundary.action(boundary.model(boundary.vector(obs)))}
   def action_processor(value):
    rad=boundary.vector(value[0])
    raw=boundary.native(rad)
    if clipper:
     target=boundary.vector(clipper.project_policy(raw,current))
    else:target=policy_target(boundary,rad,c) if predictor is not None else raw
    if predictor is not None:
     current['policy_requested_native']=boundary.action(raw)
     current['policy_clipped']={name:float(target[j]-raw[j]) for j,name in enumerate(JOINTS) if target[j]!=raw[j]}
     current['gripper_saturated']='gripper' in current['policy_clipped']
    return boundary.action(target)
   def teleop_processor(value):return boundary.action(boundary.source.to_urdf(boundary.vector(value[0])))
   if predictor:
    stack.enter_context(predictor);stack.enter_context(patch.object(official,'predict_action',predictor.predict))
   control_start=time.perf_counter();control_unix=time.time()
   sink.emit("control_start",unix_time_s=control_unix,monotonic_s=control_start,seed=seed,H=50,K=predictor.k if predictor else None,fps_nominal=20)
   official.record_loop(robot=robot,events=events,fps=20,dataset=dataset,policy=policy,preprocessor=pre,postprocessor=post,
    teleop=teleop,teleop_action_processor=teleop_processor,robot_action_processor=action_processor,robot_observation_processor=obs_processor,
    control_time_s=seconds,single_task=c['task'],display_data=False)
  status='TIME_LIMIT_REACHED'
 except TrackingStop as e:status='TRACKING_STOP';error=repr(e)
 except TimeLimitReached as e:status='TIME_LIMIT_REACHED';error=repr(e)
 except (StopRequested,KeyboardInterrupt) as e:status='OPERATOR_STOP';error=repr(e)
 except BaseException as e:status='ERROR';error=repr(e)
 finally:
  control_end=time.perf_counter()
  control_status,control_error=status,error
  recording_error=None
  recording_counts=None
  hold=None
  if error and current:sink.emit('interrupted_frame',status=status,error=error,**current)
  if send:
   hold=hold_measured(robot,c,sink,'final_hold')
   if hold['error']:
    status='ERROR'
    error=f"Hold {hold['status']}: {hold['error']} (control: {control_status}, {control_error})"
    write(out/'status.json',dict(status=status,frames=count,error=error,hold=hold,
         control_status=control_status,control_error=control_error,physical_commands_enabled=send))
  if dataset is not None:
   try:
    if count and not recording_corrupted:dataset.save_episode()
    if recording_corrupted:sink.emit('dataset_incomplete',reason='add_frame failed; retain telemetry and encoder partials, do not treat as valid LeRobot episode')
    dataset.finalize()
    if recording_corrupted:raise ValueError('LeRobot add_frame failed')
    if count:
     from .recording import check_episode
     recording_counts=check_episode(out,count)
   except Exception as e:
    recording_error=repr(e)
    status='RECORDING_ERROR'
    error=f'{error} | recording: {recording_error}' if error else recording_error
  if predictor:
   try:predictor.save_inputs()
   except Exception as e:
    recording_error=f'{recording_error or ""} query inputs: {e!r}'
    status='RECORDING_ERROR'
    error=f'{error} | {recording_error}' if error else recording_error
  if policy is not None:policy.reset()
  outcome=dict(control_status=control_status,control_error=control_error,hold=hold,recording_error=recording_error,recording_counts=recording_counts)
  sink.emit('end',status=status,frames=count,error=error,wall_s=time.perf_counter()-t0,**outcome);sink.close()
  write(out/'status.json',{**outcome,'undistort':lens.mode if lens else 'off','status':status,'frames':count,'error':error,'wall_s':time.perf_counter()-t0,
   'physical_commands_enabled':send,'success':None,'operator_scoring_required':True,
   'action_steps':predictor.k if predictor else None,
   'control_started_unix_s':control_unix,
   'control_wall_s':control_end-control_start if control_start else None,
   'effective_hz':count/(control_end-control_start) if control_start and control_end>control_start else None,
   'max_policy_delay_s':policy_delay(c) if predictor else None,'max_action_age_s':c['max_action_age_s'],
   'limit_mode':c.get('policy_limit_mode','strict') if predictor else None,
   'limit_stats':clipper.stats() if clipper else None,'position_retry':last_retry is not None,'camera_pair_retry':last_pair_retry is not None,
   'chunk_latency_s':predictor.latencies if predictor else [],'timestamps':'LeRobot fixed 20Hz index; telemetry contains actual wall times'})
 if status in ['ERROR','RECORDING_ERROR']:raise RuntimeError(error)
 return status
