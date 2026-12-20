"""Pure, testable physical boundary. No device or policy imports."""
import hashlib
import json
import os
from contextlib import contextmanager, ExitStack
from pathlib import Path
import numpy as np
from ..embodiment import JointMapping
from ..contract import JOINTS
from ..embodiment import RAD_PER_TICK
from .evidence import previous_directions, scopes, validate_probe

DEFAULT_POLICY_DELAY_S = 2.0


def policy_delay(c):
 value=c.get('max_policy_delay_s',DEFAULT_POLICY_DELAY_S)
 if type(value) not in (int,float) or not np.isfinite(value) or value<=0:
  raise ValueError('invalid timing limit max_policy_delay_s')
 return value


class StopRequested(RuntimeError):pass
class TimeLimitReached(StopRequested):pass

def device_lock(c):
 """One bundle process per actual port/camera, including symlink aliases."""
 devices=[c['robot']['port']]+[str(v['index_or_path']) for v in c['cameras'].values()]
 if c.get('leader',{}).get('port'):devices.append(c['leader']['port'])
 return lock_paths(devices)


@contextmanager
def lock_paths(devices):
 """Serialize capture, motor and focus clients on the same resolved path."""
 import fcntl
 with ExitStack() as stack:
  for device in sorted(set(os.path.realpath(d) for d in devices)):
   key=hashlib.sha256(device.encode()).hexdigest()
   f=stack.enter_context(open(f'/tmp/so101-visit-{os.getuid()}-{key}.lock','a'))
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:raise RuntimeError('device is in use by another visit process: '+device)
  yield

def require_home(boundary,native,c):
 q=boundary.model(native);h=boundary.model(c['home_native'])
 if np.max(np.abs(q[:5]-h[:5]))>c['home_tolerance_rad'] or abs(native[5]-c['home_native'][5])>c['home_gripper_tolerance_percent']:
  raise ValueError('start pose/gripper differs from recorded home; reset using supervised teleop')

def training_home(boundary,native,c,profile,*,enforce=False):
 """Compare complete poses in the units used by the session HOME checks."""
 actual=np.asarray(native,dtype=float)
 starts=np.asarray(profile['qpos_rad'],dtype=float)
 if actual.shape!=(6,) or starts.ndim!=2 or starts.shape[1]!=6 or not len(starts):
  raise ValueError('Expected a measured pose and one or more six-joint training starts')
 reference=boundary.native(starts)
 tol=np.array([np.degrees(c['home_tolerance_rad'])]*5+[c['home_gripper_tolerance_percent']])
 if not np.isfinite(np.r_[actual,tol]).all() or np.any(tol<=0):
  raise ValueError('Invalid measured pose or HOME tolerance')
 diff=actual-reference
 relative=np.abs(diff)/tol
 i=int(np.argmin(relative.max(axis=1)))
 outside={name:float(diff[i,j]) for j,name in enumerate(JOINTS) if relative[i,j]>1}
 # Only a single demonstrated starting pose defines a fixed training HOME.
 fixed=len(reference)==1
 if enforce and fixed and outside:
  raise ValueError(f'Start differs from training HOME (degrees, gripper percentage points): {outside}')
 # Is there any reading that could pass both HOME checks? This is purely numerical.
 session_home=np.asarray(c.get('home_native'),dtype=float)
 disjoint=[]
 compatible=None
 if fixed and session_home.shape==(6,) and np.isfinite(session_home).all():
  disjoint=[JOINTS[j] for j in np.flatnonzero(np.abs(session_home-reference[0])>2*tol)]
  compatible=not disjoint
 return dict(training_episodes=profile['episodes'],distinct_starts=len(starts),fixed_home=fixed,
             session_home_compatible=compatible,disjoint_tolerances=disjoint,
             within_tolerance=not outside,measured_native=actual.tolist(),nearest_native=reference[i].tolist(),
             delta_native=diff[i].tolist(),outside_tolerance=outside)


def hardware_bounds(c):
 bounds=np.asarray(c.get('absolute_limits_native'),dtype=float)
 if (bounds.shape!=(6,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1])
     or bounds[5,0]<0 or bounds[5,1]>100):
  raise ValueError('Six measured joint intervals required, gripper within [0,100]')
 return bounds


def fixed_target(b,profile):
 q=np.asarray(profile['qpos_rad'],float)
 if q.shape!=(1,6):raise ValueError('Automatic HOME requires one unique training pose')
 # Training HOME originated on the encoder lattice. Rounding the archived
 # float32 angles toward zero loses one tick on three axes in this profile.
 target=b.native(q[0])
 ticks=b.mapping.encoder_ticks(target)
 nearest=np.rint(ticks)
 if not np.allclose(ticks,nearest,atol=1.e-4,rtol=0):return target
 target=b.from_ticks(nearest)
 target+=np.where(b.mapping.driver_command(target)[1]['encoder_ticks']<nearest,1e-9,0.)
 if not np.array_equal(b.mapping.driver_command(target)[1]['encoder_ticks'],nearest):
  raise ValueError('Training HOME cannot be represented in driver coordinates')
 return target


def home_limits(c,key):
 pair=c.get('home_motion',{}).get(key)
 if (not isinstance(pair,(list,tuple)) or len(pair)!=2
     or any(type(v) not in (int,float) or not np.isfinite(v) or v<=0 for v in pair)):
  raise ValueError(f'home_motion.{key} needs positive arm degrees and gripper percentage points')
 return np.array([pair[0]]*5+[pair[1]],dtype=float)


def home_error(measured,target,c,key='settle_tolerance'):
 actual=np.asarray(measured,float)
 goal=np.asarray(target,float)
 if actual.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([actual,goal]).all():
  raise ValueError('Expected six finite HOME readings and targets')
 limit=home_limits(c,key)
 error=actual-goal
 outside={name:float(error[i]) for i,name in enumerate(JOINTS) if abs(error[i])>limit[i]}
 return dict(target_native=goal.tolist(),measured_native=actual.tolist(),delta_native=error.tolist(),
             tolerance_native=limit.tolist(),outside=outside,within_tolerance=not outside)


def require_settled_home(report,stage):
 if not report['within_tolerance']:
  raise ValueError(f"HOME drift at {stage} (degrees, gripper percentage points): {report['outside']}")


def home_plan(boundary,c,urdf,start,target):
 """A short, monotone joint interpolation near the demonstrated pose only."""
 span=home_limits(c,'max_displacement')
 speed=home_limits(c,'max_speed')
 tolerance=home_limits(c,'settle_tolerance')
 tracking=home_limits(c,'max_tracking_error')
 relative=relative_limits(c)
 if relative is not None:
  tracking=np.minimum(tracking,[relative[j] for j in JOINTS])
 delta=target-start
 if np.any(np.abs(delta)>span):
  outside=home_error(start,target,c,'max_displacement')['outside']
  raise ValueError(f'Too far from training HOME for local alignment. Reposition under supervision. '
                   f'Measured minus target (degrees, gripper percentage points): {outside}')
 # Smoothstep stays between its endpoints. Include driver quantization in the checks.
 # The derivative peaks at 1.5. Never skip setpoints to catch up with wall time.
 step=np.minimum(speed/c['fps'],tracking/2)
 n=max(1,int(np.ceil(1.5*np.max(np.abs(delta)/step))))
 if n>10*c['fps']:raise ValueError('HOME path exceeds the 10 s motion budget')
 t=np.arange(1,n+1,dtype=float)[:,None]/n
 path=start+delta*(t*t*(3-2*t))
 path[-1]=target
 actual,_=boundary.mapping.driver_command(path)
 check_home_positions(boundary,c,urdf,np.vstack((start,path,boundary.mapping.from_urdf(actual))))
 require_home(boundary,target,c)
 require_home(boundary,boundary.mapping.from_urdf(actual[-1]),c)
 if np.any(np.abs(boundary.mapping.from_urdf(actual[-1])-target)>tolerance):
  raise ValueError('HOME tolerance is smaller than the motor rounding error')
 return path,tracking,tolerance


def check_home_positions(boundary,c,urdf,values):
 native=np.asarray(values,float)
 hw=hardware_bounds(c)
 rad=boundary.model(native)
 # The physical gripper can start fully closed. Use inclusive stops here,
 # separately from the numerical margin used by the planner.
 if np.any((native<hw[:,0]-1e-9)|(native>hw[:,1]+1e-9)):
  raise ValueError('HOME outside measured limits')
 if np.any((rad<urdf[:,0])|(rad>urdf[:,1])):
  raise ValueError('HOME outside URDF limits')


def joint_envelope(boundary,c,urdf_limits):
 """Intersect measured follower limits with URDF in radians, allowing for float32."""
 hw=np.sort(boundary.model(hardware_bounds(c).T).T,axis=1)
 limits=np.column_stack((np.maximum(hw[:,0],urdf_limits[:,0]),np.minimum(hw[:,1],urdf_limits[:,1])))
 # Leave a numerical margin larger than the motion planner's 1e-6 rad tolerance.
 limits+=np.array([1.e-5,-1.e-5])
 # The simulator stores joint goals in float32. Round both limits inward
 # so a gripper at CLOSE_EMPTY is still legal in the RETURN_HOME goal.
 stored=limits.astype(np.float32)
 inward=np.array([np.inf,-np.inf],dtype=np.float32)
 outward=(stored.astype(float)-limits)*np.array([1.,-1.])<0
 limits=np.where(outward,np.nextafter(stored,inward),stored).astype(float)
 if not np.isfinite(limits).all() or np.any(limits[:,0]>=limits[:,1]):
  raise ValueError('No usable intersection of URDF and follower limits')
 return limits


POLICY_LIMIT_MODES=('strict','clip','sim_closed')


def policy_target(boundary,action_rad,c):
 """Map VLA requests to native units. Never apply this to observations or teleop."""
 target=boundary.native(action_rad)
 mode=c.get('policy_limit_mode','strict')
 if mode not in POLICY_LIMIT_MODES:
  raise ValueError('Unknown policy_limit_mode')
 if mode=='clip':
  from .limits import effective_bounds
  lo,hi=effective_bounds(boundary,hardware_bounds(c))
  return np.clip(target,lo,hi)
 if mode=='sim_closed' and c['absolute_limits_native'][5][0]==0:
  # S only. Accept close requests inside the simulator range. The full gate still runs.
  close=(target[...,5]<0)&(np.asarray(action_rad)[...,5]>=c.get('_sim_close_floor_rad',0.))
  target[...,5]=np.where(close,0.,target[...,5])
 return target


def relative_limits(c):
 """An explicit null selects the LeRobot 0.4.4 default. A partial mapping is invalid."""
 if 'max_relative_target' not in c:
  raise ValueError('Specify max_relative_target as null or six positive values')
 limits=c['max_relative_target']
 if limits is None:return None
 if (not isinstance(limits,dict) or set(limits)!=set(JOINTS)
     or any(type(v) not in (int,float) or not np.isfinite(v) or v<=0 for v in limits.values())):
  raise ValueError('max_relative_target requires six positive finite values or explicit null')
 return limits


def capture_files(folder, events):
 """A captured probe needs both complete pairs, bound to the measured positions."""
 if not any(e.get('capture') for e in events if e['event']=='probe_start'):
  return []
 metadata=folder/'probe_views.json'
 if not metadata.is_file():raise ValueError('Нет подтверждения записи четырёх кадров пробы')
 views=read(metadata)
 paths=[metadata]
 poses={'before':next(e['start'] for e in events if e['event']=='test_command'),
        'after':next(e['native'] for e in reversed(events) if e['event']=='measured')}
 for label,pose in poses.items():
  if not np.array_equal(views[label]['native'],pose):
   raise ValueError('Поза в метаданных снимка не совпадает с пробой')
  for role in ('front','wrist'):
   image=folder/f'{label}_{role}.png'
   if not image.is_file() or image.stat().st_size==0 or digest(image)!=views[label]['image_sha256'][role]:
    raise ValueError(f'Отсутствует или изменён кадр пробы {image.name}')
   paths.append(image)
 return paths


def qualification_progress(session, expected_context, *, reuse=False, approved=None):
 s=Path(session);evidence={};readbacks=0;issues={};latest={};unidentified=[]
 def allowed(paths):
  return approved is None or all(str(p.relative_to(s)) in approved for p in paths)
 def include(paths):
  for p in paths:evidence[str(p.relative_to(s))]=digest(p)
 for f in sorted((s/'checks').glob('*/*.jsonl')):
  if f.name not in ('readback.jsonl','joint_test.jsonl'):continue
  context=f.parent/'context.json'
  if not context.is_file():continue
  ctx=read(context)
  files=[context,f]
  if f.name=='readback.jsonl':
   result=f.parent/'result.json'
   files.append(result)
   if ctx!=expected_context or not allowed(files):continue
   try:
    events=[json.loads(line) for line in f.read_text().splitlines()]
    values=np.asarray([e['native'] for e in events if e['event']=='readback'],float)
    if values.ndim!=2 or values.shape[1]!=6 or not np.isfinite(values).all():continue
    report=read(result) if result.is_file() else {}
    if report.get('status')!='READ_ONLY_CAPTURED' or report.get('samples')!=len(values):
     raise ValueError('Неполная запись observe')
    readbacks+=len(values)
    include(files)
   except (ValueError,KeyError,IndexError,TypeError) as error:issues[f.parent.name]=str(error)
   continue
  if any(ctx.get(k)!=expected_context[k] for k in ('mechanics','profile_sha256','robot_calibration_sha256')):
   continue
  # Read even unsigned probes. A failed or unreviewed newer attempt supersedes
  # an earlier success for this direction, including one imported from day01.
  direction=None
  stamp=f.stat().st_mtime_ns
  valid=False
  try:
   events=[]
   for line in f.read_text().splitlines():
    event=json.loads(line)
    if not isinstance(event,dict):raise ValueError('Invalid event')
    if event.get('event') in ('probe_start','test_command'):
     joint,delta=event['joint'],float(event['delta'])
     if joint not in JOINTS or not np.isfinite(delta) or delta==0:raise ValueError('Invalid direction')
     key=(joint,1 if delta>0 else -1)
     if direction is not None and key!=direction:raise ValueError('Probe direction changed')
     direction=key
     if event['event']=='probe_start':stamp=int(event['started_ns'])
    events.append(event)
   validate_probe(events,None,expected_context['gripper_ticks'],legacy=False)
   files.extend(capture_files(f.parent,events))
   if not allowed(files):raise ValueError('Новая проба требует повторного подтверждения')
   valid=True
  except (ValueError,KeyError,IndexError,TypeError,OverflowError) as error:
   issues[f.parent.name]=str(error)
   if direction is None:unidentified.append(f.parent.name)
  if direction is not None:
   # Fail closed on ambiguous timestamps.
   if direction not in latest or stamp>=latest[direction][0]:
    if direction in latest and stamp==latest[direction][0]:valid=False
    latest[direction]=(stamp,valid,files)
 local=set()
 for key,(_,valid,files) in latest.items():
  if valid:
   local.add(key)
   include(files)
 seen=local.copy()
 if reuse:
  previous,archived=previous_directions(s,expected_context,digest,issues,approved=approved,exclude=set(latest))
  evidence.update(previous);seen.update(archived)
 missing=[f'{j}:{sign:+d}' for j in JOINTS for sign in (-1,1) if (j,sign) not in seen]
 return evidence,dict(current_readbacks=readbacks,current_directions=len(local),
                      prior_directions=len(seen-local),missing=missing,issues=issues,unidentified_probes=unidentified)


def qualification_evidence(session, expected_context, *, reuse=False, approved=None):
 evidence,report=qualification_progress(session,expected_context,reuse=reuse,approved=approved)
 if report['current_readbacks']<2 or report['missing'] or report['unidentified_probes']:
  raise ValueError('Current readback and both directions required: '+json.dumps(report,ensure_ascii=False))
 return evidence


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

class Boundary:
 """Model radians in the training frame, driver units in the active calibration."""
 def __init__(self,path,transfer=None):
  self.source=self.mapping=JointMapping.load(path)
  self.names=JOINTS
  self.shift=np.zeros(6,dtype=int)
  if transfer is None:return
  if not isinstance(transfer,dict) or transfer.get("source_profile_id")!=self.source.profile_id:
   raise ValueError("Calibration transfer source mismatch")
  old=self.source.profile["follower_calibration"]
  new=transfer.get("follower_calibration")
  if not isinstance(new,dict) or set(new)!=set(self.names):
   raise ValueError("Expected six follower calibration records")
  for i,name in enumerate(self.names):
   a,v=old[name],new[name]
   if (not isinstance(v,dict) or set(v)!=set(a) or any(type(x) is not int for x in v.values())
       or v["id"]!=a["id"] or v["drive_mode"]!=a["drive_mode"] or v["drive_mode"]!=0
       or not 0<=v["range_min"]<v["range_max"]<=4095 or abs(v["homing_offset"])>2047):
    raise ValueError("Invalid replacement calibration for "+name)
   # The two registers already include their offsets. Only their difference
   # is needed. A continuous transfer must not wrap inside the working range.
   shift=(v["homing_offset"]-a["homing_offset"]+2048)%4096-2048
   if shift==-2048 or v["range_min"]+shift<0 or v["range_max"]+shift>4095:
    raise ValueError("Ambiguous encoder rollover for "+name)
   self.shift[i]=shift
  if transfer.get("shift_ticks")!=self.shift.tolist():
   raise ValueError("Calibration transfer shift mismatch")
  evidence=dict(self.source.profile["evidence"],source_profile_id=self.source.profile_id,shift_ticks=self.shift.tolist())
  self.mapping=JointMapping.from_calibration(new,evidence=evidence)
 def model(self,x):return self.mapping.to_urdf(x)+self.shift*RAD_PER_TICK
 def native(self,x):return self.mapping.from_urdf(self.mapping._values(x)-self.shift*RAD_PER_TICK)
 def from_ticks(self,ticks):
  """Register counts are local, unlike radian targets coming from a policy."""
  return self.mapping.from_urdf((np.asarray(ticks)-2048)*RAD_PER_TICK)
 def validate_bounds(self,c):
  limits=hardware_bounds(c)
  cal=self.mapping.profile['follower_calibration']
  lo,hi=self.mapping.encoder_ticks(limits.T)
  for i,name in enumerate(self.names):
   if lo[i]<cal[name]['range_min']-1e-8 or hi[i]>cal[name]['range_max']+1e-8:
    raise ValueError("Session limits exceed replacement calibration for "+name)
 def vector(self,obs):
  x=np.array([obs[n+'.pos'] for n in self.names],dtype=float)
  self.mapping._values(x);return x
 def action(self,x):return dict(zip([n+'.pos' for n in self.names],map(float,x)))

def command_gate(values,bounds,*,age,max_age,stopped):
 if stopped:raise StopRequested('stop requested; no next command sent')
 x=np.asarray(values,float);b=np.asarray(bounds,float)
 if x.shape!=(6,) or b.shape!=(6,2) or not np.isfinite(np.r_[x,b.ravel(),age,max_age]).all():raise ValueError('nonfinite or invalid command/bounds/time')
 if max_age<=0 or age<0 or age>max_age:raise ValueError('stale action/observation')
 if np.any(b[:,0]>=b[:,1]):raise ValueError('invalid command bounds')
 bad=(x<b[:,0])|(x>b[:,1])
 if bad.any():
  details={JOINTS[i]:dict(request=float(x[i]),allowed=b[i].tolist()) for i in np.flatnonzero(bad)}
  raise ValueError(f'absolute hardware limit exceeded; target not clipped: {details}')
 return x.tolist()

def validate_session(c,armed=False):
 if c.get('policy_limit_mode','strict') not in POLICY_LIMIT_MODES:raise ValueError('Unknown policy_limit_mode')
 if c.get('fps')!=20 or c.get('H')!=50 or c.get('K')!=20:raise ValueError('expected frozen 20Hz H50 K20')
 if set(c.get('cameras',{}))!={'front','wrist'}:raise ValueError('front/wrist required')
 for name,cam in c['cameras'].items():
  if not cam.get('index_or_path') or any(type(cam.get(k)) is not int or cam[k]<=0 for k in ['width','height','fps']):raise ValueError('camera devices/modes must be configured')
  if cam.get('color_mode')!='RGB' or cam.get('rotation')!=0:raise ValueError('unqualified image transform')
 r=c.get('robot',{})
 if not r.get('port') or not r.get('id') or not r.get('calibration_dir'):raise ValueError('robot identity/calibration missing')
 if not c.get('task'):raise ValueError('task required')
 policy_delay(c)
 for name in ['max_camera_age_s','max_camera_skew_s','max_action_age_s']:
  if type(c.get(name)) not in (int,float) or not np.isfinite(c[name]) or c[name]<=0:raise ValueError('invalid timing limit '+name)
 if armed:
  b=hardware_bounds(c);h=np.asarray(c.get('home_native'),float)
  if h.shape!=(6,) or not np.isfinite(h).all() or np.any(h<b[:,0]) or np.any(h>b[:,1]):raise ValueError('measured hardware bounds/home required')
  relative_limits(c)
  for k in ['home_tolerance_rad','home_gripper_tolerance_percent']:
   if type(c.get(k)) not in (int,float) or not np.isfinite(c[k]) or c[k]<=0:raise ValueError('invalid home tolerance')
 return c

class CameraTimingError(ValueError):
 """A complete pair is old or out of sync. A new observation may help."""


def validate_camera_times(times,now,c):
 ages={name:now-stamp for name,stamp in times.items()}
 for name,age in ages.items():
  if not np.isfinite(age) or age<0:raise ValueError('invalid/future camera '+name)
 for name,age in ages.items():
  if age>c['max_camera_age_s']:
   raise CameraTimingError(f"stale camera {name}: {age*1000:.1f} ms > {c['max_camera_age_s']*1000:g} ms")
 skew=max(times.values())-min(times.values())
 if skew>c['max_camera_skew_s']:
  raise CameraTimingError(f"camera skew exceeds limit: {skew*1000:.1f} ms > {c['max_camera_skew_s']*1000:g} ms")


def validate_camera_snapshot(frames,times,now,c):
 if set(frames)!=set(c['cameras']) or set(times)!=set(frames):raise ValueError('missing camera')
 for name,img in frames.items():
  cfg=c['cameras'][name]
  if img.dtype!=np.uint8 or img.shape!=(cfg['height'],cfg['width'],3):raise ValueError('camera shape/color contract mismatch')
 validate_camera_times(times,now,c)


def qualification_context(root, session):
 """Bind physical checks to the settings/profile actually present at capture."""
 root=Path(root);s=Path(session);c=read(s/'config.json')
 result={'config_sha256':digest(s/'config.json'),'profile_sha256':digest(root/'configs/robot/profile.json')}
 result['models_sha256']=digest(root/'configs/robot/models.json')
 result['mechanics']=scopes(c)['mechanics']
 grip=(c.get('calibration_transfer') or read(root/'configs/robot/profile.json'))['follower_calibration']['gripper']
 result['gripper_ticks']=grip['range_max']-grip['range_min']
 for role in ['robot','leader']:
  r=c.get(role,{})
  if not r.get('calibration_dir') or not r.get('id'):continue
  cal=Path(r['calibration_dir']);cal=cal if cal.is_absolute() else s/cal
  path=cal/(r['id']+'.json')
  result[role+'_calibration_sha256']=digest(path) if path.is_file() else None
 return result
