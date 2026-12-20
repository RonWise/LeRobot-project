"""Offline qualification checks and shared functions for supervised robot runs."""
import argparse
import json
from pathlib import Path
import sys
import time

from .core import (
    Boundary, digest, fixed_target, joint_envelope, qualification_context,
    qualification_evidence, read, training_home, validate_session, write,
)
from .optics import LensCorrection


def config(session,armed=False):return validate_session(read(Path(session)/'config.json'),armed)


def mapping(root,c=None):
 if c is None or 'calibration_transfer' not in c:return Boundary(root/'configs/robot/profile.json')
 if not c['calibration_transfer']:raise ValueError('Missing calibration transfer')
 b=Boundary(root/'configs/robot/profile.json',c['calibration_transfer'])
 b.validate_bounds(c)
 return b


def sink_at(path):
 from ..lab_toolkit.recorder import Sink
 return Sink(path)


def verify(root):
 expected=read(root/'configs/robot/BUNDLE_SHA256.json');bad=[]
 for name,sha in expected.items():
  p=root/name
  if not p.is_file() or digest(p)!=sha:bad.append(name)
 if bad:raise ValueError('bundle hash mismatch: '+', '.join(bad))
 return {'verified_files':len(expected),'hardware':'NOT_RUN'}


def preflight(root,session,armed=False):
 c=config(session,armed);b=mapping(root,c)
 cal=Path(c['robot']['calibration_dir'])
 if not cal.is_absolute():cal=Path(session)/cal
 if read(cal/(c['robot']['id']+'.json'))!=b.mapping.profile['follower_calibration']:raise ValueError('motor calibration differs from checkpoint coordinate profile')
 if armed:
  q=read(Path(session)/'qualification.json')
  if q.get('context')!=qualification_context(root,session):raise ValueError('qualification context changed; repeat checks for current configuration')
  if q.get('config_sha256')!=digest(Path(session)/'config.json') or not q.get('operator_reviewed'):raise ValueError('hardware interface review missing or config changed')
  for name,sha in q.get('evidence',{}).items():
   if digest(Path(session)/name)!=sha:raise ValueError('qualification evidence changed')
  if not q.get('operator_reviewed') or not q.get('review_note','').strip() or not q.get('evidence'):
   raise ValueError('Reviewed qualification evidence required')
  # Validate the same evidence that was signed off. Later camera checks can add files.
  qualification_evidence(session,q['context'],reuse=q.get('reuse_directions',False),approved=q['evidence'])
 return {'config':c,'profile_id':b.mapping.profile_id,'status':'CONFIG_CHECKED_NOT_PHYSICAL_CERTIFICATION'}


def start_profile(root,model):
 settings=read(root/'configs/robot/models.json')
 name=settings['models'][model]['training_home']
 return settings['training_homes'][name]


def fixed_home(root,b,model):
 manifest=read(root/'configs/robot/BUNDLE_SHA256.json')
 for file in ('configs/robot/models.json','configs/robot/profile.json'):
  if manifest.get(file)!=digest(root/file):raise ValueError('HOME source changed: '+file)
 profile=start_profile(root,model)
 return fixed_target(b,profile)


def robot_ranges(root,boundary):
 from ..tcp_contract import URDFKinematics
 urdf=root/'assets/robots/so101/so101.urdf'
 if digest(urdf)!=boundary.mapping.profile['evidence']['source_sha256']['assets/robots/so101/so101.urdf']:
  raise ValueError('Robot URDF differs from the coordinate profile')
 return URDFKinematics(urdf).limits


def policy_config(root,b,c,model):
 mode=c.get('policy_limit_mode','strict')
 if mode=='sim_closed' and model!='S':mode='strict'
 result=dict(c,policy_limit_mode=mode)
 if mode=='sim_closed':result['_sim_close_floor_rad']=float(robot_ranges(root,b)[5,0])
 return result


def observe(root,session,out,seconds,verify_optics=False):
 from .runtime import make_robot,connect,cleanup
 from ..lab_toolkit.recorder import TimestampLock
 from contextlib import ExitStack
 from unittest.mock import patch
 from .core import validate_camera_snapshot
 from PIL import Image
 c=preflight(root,session)['config'];b=mapping(root,c)
 out.mkdir(parents=True,exist_ok=False);write(out/'context.json',qualification_context(root,session));sink=sink_at(out/'readback.jsonl');robot=make_robot(c,session,b)
 try:
  connect(robot,armed=False,c=c,sink=sink)
  evidence={}
  if verify_optics:
   lens=LensCorrection(root,c['cameras'],'both')
   evidence=dict(controls=lens.check_controls(),optics_sha256=lens.metadata['profiles_sha256'],
                 wrist_K_sha256=lens.metadata['cameras']['wrist']['sha256'],profile_sha256=digest(root/'configs/robot/profile.json'))
  with ExitStack() as stack:
   locks={}
   for name,cam in robot.cameras.items():
    locks[name]=TimestampLock(cam.frame_lock,cam);stack.enter_context(patch.object(cam,'frame_lock',locks[name]))
   start=time.perf_counter();i=0
   while time.perf_counter()-start<seconds:
    obs=robot.get_observation();now=time.perf_counter()
    stamps={n:lock.local.snapshot[1] for n,lock in locks.items()}
    validate_camera_snapshot({k:obs[k] for k in locks},stamps,now,c)
    q=b.vector(obs)
    sink.emit('readback',index=i,native=q,model_rad=b.model(q),camera_receive_s=stamps)
    if i%10==0:
     for n in locks:Image.fromarray(obs[n]).save(out/(n+'_latest.png'))
     write(out/'latest.json',{'native':q.tolist(),'model_rad':b.model(q).tolist(),'camera_age_s':{n:now-t for n,t in stamps.items()},
          'image_sha256':{n:digest(out/(n+'_latest.png')) for n in locks},**evidence})
     print('[Read-only] '+json.dumps(q.tolist()),flush=True)
    i+=1;time.sleep(.05)
  if i:
   # Report exactly the pose paired with the most recent saved RGB frames.
   q=read(out/'latest.json')['native']
   starts={model:training_home(b,q,c,start_profile(root,model)) for model in ('S','R','SR')}
   write(out/'training_home.json',starts)
   print('[Training HOME] '+json.dumps(starts),flush=True)
  write(out/'result.json',{'status':'READ_ONLY_CAPTURED','samples':i,'hardware_limits_qualified':False})
 finally:cleanup(robot,False,sink);sink.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "env", "preflight"])
    parser.add_argument("--session", type=Path, default=Path("outputs/lab/day02_lelab"))
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "env":
        import lerobot
        import torch
        report = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                      cuda_available=torch.cuda.is_available(), lerobot=lerobot.__file__)
    elif args.command == "verify":
        report = verify(root)
    else:
        from tools.so101_lab.day3_mplib import load
        load(args.session.resolve())
        result = preflight(root, args.session.resolve(), armed=True)
        report = dict(profile_id=result["profile_id"], qualification="verified", hardware="NOT_RUN")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
