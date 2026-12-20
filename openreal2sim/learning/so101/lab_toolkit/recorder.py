"""Scoped instrumentation around official record_loop. No upstream source changes."""
import argparse
from contextlib import ExitStack,contextmanager
import copy
import inspect
import json
from pathlib import Path
import sys
import threading
import time
import uuid
from unittest.mock import patch
import numpy as np


def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    return v


class Sink:
    def __init__(self,path):self.file=Path(path).open('x');self.count=0
    def emit(self,kind,**data):
        self.file.write(json.dumps(plain(dict(event=kind,sequence=self.count,host_monotonic_s=time.perf_counter(),**data)),allow_nan=False)+'\n')
        self.file.flush();self.count+=1
    def close(self):self.file.close()


class TimestampLock:
    """Tap the SAME locked snapshot read by upstream read_latest; no duplicate reads."""
    def __init__(self,lock,camera):self.lock=lock;self.camera=camera;self.local=threading.local()
    def __enter__(self):self.lock.acquire();return self
    def __exit__(self,*exc):
        self.local.snapshot=(self.camera.latest_frame,self.camera.latest_timestamp)
        self.lock.release()


def instrument_loop(original,sink):
    underlying=original
    while 'robot' not in inspect.signature(underlying).parameters:
        candidates=[c.cell_contents for c in (underlying.__closure__ or ()) if callable(c.cell_contents)]
        if len(candidates)!=1:raise RuntimeError('unsupported upstream record_loop wrapper')
        underlying=candidates[0]
    signature=inspect.signature(underlying)
    def run(*args,**kwargs):
        call=signature.bind(*args,**kwargs);call.apply_defaults();kw=call.arguments
        if kw.get('policy') is not None:raise ValueError('this laboratory recorder only supports supervised teleoperation')
        robot=kw['robot'];teleop=kw['teleop'];dataset=kw.get('dataset');attempt=uuid.uuid4().hex
        if isinstance(teleop,list) or teleop is None:raise ValueError('one SO-101 leader required')
        current={};frame_count=[0];loop_start=time.perf_counter()
        sink.emit('loop_begin',attempt=attempt,recording=dataset is not None,fps=kw['fps'])
        def snapshot_action(value):return copy.deepcopy(plain(value))
        with ExitStack() as stack:
            bus=robot.bus
            for method in ['sync_read','sync_write','_sync_write','_normalize']:
                if not hasattr(bus,method):continue
                base=getattr(bus,method)
                def bus_call(*a,_base=base,_method=method,**k):
                    start=time.perf_counter()
                    try:
                        result=_base(*a,**k)
                        event={'method':_method,'start_s':start,'end_s':time.perf_counter(),'args':plain(a),'kwargs':plain(k)}
                        if _method in ['sync_read','_normalize']:event['result']=plain(result)
                        current.setdefault('motor_calls',[]).append(event)
                        return result
                    except BaseException as e:
                        sink.emit('motor_error',attempt=attempt,method=_method,error=repr(e),start_s=start)
                        raise
                stack.enter_context(patch.object(bus,method,bus_call))
            for name,cam in robot.cameras.items():
                lock=TimestampLock(cam.frame_lock,cam)
                stack.enter_context(patch.object(cam,'frame_lock',lock))
                base=cam.read_latest
                def camera_read(*a,_base=base,_lock=lock,_name=name,**k):
                    start=time.perf_counter();value=_base(*a,**k)
                    frame,timestamp=_lock.local.snapshot
                    if frame is not value:raise RuntimeError('upstream camera snapshot semantics changed')
                    current.setdefault('cameras',{})[_name]={'receive_s':timestamp,'read_start_s':start,'read_end_s':time.perf_counter(),
                                                           'timestamp_kind':'software_receive_after_postprocessing'}
                    return value
                stack.enter_context(patch.object(cam,'read_latest',camera_read))
            base_obs=robot.get_observation
            def observe():
                current.clear();current.update(attempt=attempt,observation_start_s=time.perf_counter())
                obs=base_obs();current['observation_end_s']=time.perf_counter()
                current['measured_state']={k:plain(v) for k,v in obs.items() if k.endswith('.pos')}
                return obs
            stack.enter_context(patch.object(robot,'get_observation',observe))
            base_teleop=teleop.get_action
            def request():
                value=base_teleop();current['requested_target']=snapshot_action(value);return value
            stack.enter_context(patch.object(teleop,'get_action',request))
            base_processor=kw['robot_action_processor']
            def process(value):
                current['recorded_action_before_dataset']=snapshot_action(value[0])
                result=base_processor(value);current['processed_target']=snapshot_action(result);return result
            kw['robot_action_processor']=process
            base_send=robot.send_action
            def send(action):
                current['driver_requested_target']=snapshot_action(action);current['command_start_s']=time.perf_counter()
                result=base_send(action);current['command_done_s']=time.perf_counter()
                current['returned_driver_target']=snapshot_action(result)
                current['driver_clipping']={k:bool(v!=result.get(k)) for k,v in action.items()}
                if dataset is None:sink.emit('unrecorded_action',**current)
                return result
            stack.enter_context(patch.object(robot,'send_action',send))
            if dataset is not None:
                base_add=dataset.add_frame
                def add(frame,*a,**k):
                    ep=int(dataset.episode_buffer['episode_index']);idx=int(dataset.episode_buffer['size'])
                    action=snapshot_action(frame['action']);state=snapshot_action(frame['observation.state'])
                    result=base_add(frame,*a,**k)
                    sink.emit('frame',**current,episode_index=ep,frame_index=idx,recorded_action=action,
                              recorded_state=state,scheduled_s=loop_start+frame_count[0]/kw['fps'])
                    frame_count[0]+=1;return result
                stack.enter_context(patch.object(dataset,'add_frame',add))
            try:return original(**kw)
            except BaseException as e:
                sink.emit('loop_error',attempt=attempt,error=repr(e));raise
            finally:sink.emit('loop_end',attempt=attempt,frames=frame_count[0])
    return run



@contextmanager
def instrument_session(official,sink):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    saving=set()
    with ExitStack() as stack:
        stack.enter_context(patch.object(official,'record_loop',instrument_loop(official.record_loop,sink)))
        for name in ['save_episode','clear_episode_buffer']:
            original=getattr(LeRobotDataset,name)
            def episode(self,*a,_name=name,_original=original,**k):
                if _name=='clear_episode_buffer' and id(self) in saving:return _original(self,*a,**k)
                ep=int(np.asarray(self.episode_buffer['episode_index']).ravel()[0]);size=int(self.episode_buffer['size'])
                if _name=='save_episode':saving.add(id(self))
                try:result=_original(self,*a,**k)
                finally:saving.discard(id(self))
                sink.emit('episode_saved' if _name=='save_episode' else 'episode_discarded',episode_index=ep,frames=size)
                return result
            stack.enter_context(patch.object(LeRobotDataset,name,episode))
        yield

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--sidecar',type=Path,required=True);p.add_argument('--operator-present',action='store_true')
    args,rest=p.parse_known_args()
    if not args.operator_present:p.error('operator-present required for hardware connection and supervised teleoperation')
    if '--dataset.video=false' in rest:p.error('pinned recorder excludes image features when video=false')
    if any(x.startswith('--policy') for x in rest):p.error('physical policy rollouts are outside this toolkit')
    required=['--robot.type=so101_follower','--teleop.type=so101_leader','--dataset.push_to_hub=false',
              '--robot.use_degrees=true','--teleop.use_degrees=true']
    if any(x not in rest for x in required):p.error('explicit SO-101 dual-camera teleop, use_degrees=true and push_to_hub=false required')
    if not any(x.startswith('--robot.max_relative_target=') for x in rest):p.error('measured per-joint relative limits must be provided')
    from lerobot.scripts import lerobot_record as official
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    sink=Sink(args.sidecar);sink.emit('session',hardware_status='PROVISIONAL',clock='time.perf_counter',raw_sync_write_is_ack=False)
    try:
        with instrument_session(official,sink):
            base_factory=official.make_robot_from_config
            def factory(cfg):
                if set(cfg.cameras)!={'front','wrist'}:raise ValueError('exactly front and wrist cameras required')
                from .geometry_reuse import NAMES
                if not isinstance(cfg.max_relative_target,dict) or set(cfg.max_relative_target)!=set(NAMES):raise ValueError('six measured per-joint relative limits required')
                if any(not np.isfinite(v) or v<=0 for v in cfg.max_relative_target.values()):raise ValueError('relative limits must be finite positive values')
                robot=base_factory(cfg)
                from .calibration import digest,read
                from ..laboratory.session import check_calibration
                if not robot.calibration_fpath.is_file() or check_calibration(read(robot.calibration_fpath)):
                    raise ValueError('existing qualified calibration JSON required before recording')
                import lerobot.motors.motors_bus as motor_module
                sink.emit('robot_contract',joint_names=NAMES,driver_units=['degrees']*5+['range_0_100'],
                          robot_id=cfg.id,use_degrees=cfg.use_degrees,calibration_path=str(robot.calibration_fpath),
                          calibration_sha256=digest(robot.calibration_fpath),max_relative_target=cfg.max_relative_target,
                          recorder_source_sha256=digest(official.__file__),motor_source_sha256=digest(motor_module.__file__))
                return robot
            with patch.object(official,'make_robot_from_config',factory):
                sys.argv=[sys.argv[0]]+rest;official.main()
    finally:sink.close()
