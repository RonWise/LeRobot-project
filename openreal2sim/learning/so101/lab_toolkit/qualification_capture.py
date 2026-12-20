"""Read-only paired-camera/joint acquisition for SO101 real/sim qualification.

No motor writes, torque changes, motion generation, or calibration fitting.
Hardware imports are lazy. CLI and core checks work without an attached robot.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time

import cv2
import numpy as np

from ..lab_deployment.core import lock_paths
from ..laboratory.session import JOINTS, check_calibration

ROOT = Path(__file__).resolve().parents[4]
GROUPS = ('static', 'gripper', 'front_intrinsics', 'wrist_intrinsics')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f: json.dump(data, f, indent=2, allow_nan=False); f.write('\n')


def plans():
    descriptions = [
        'Центр, средняя высота, нейтральная кисть',
        'Слева, средняя высота', 'Справа, средняя высота',
        'Центр, выше предыдущего', 'Центр, ниже предыдущего, без контакта со столом',
        'Кисть повернута в одну сторону, видны губки и метки',
        'Кисть повернута в другую сторону',
        'Другой изгиб локтя/кисти, без выпрямления в упор',
        'Контроль: слева, новая промежуточная высота',
        'Контроль: справа, новая промежуточная высота',
        'Контроль: центр, новый поворот кисти',
        'Контроль: новая комбинация сгиба локтя и кисти']
    result = {'static': [dict(id=f'p{i+1:02}', split='train' if i < 8 else 'heldout', instruction=d)
                         for i,d in enumerate(descriptions)]}
    result['gripper'] = [dict(id=f'g_{direction}_{i+1:02}',split='heldout' if i==3 else 'train',
        instruction=f'{direction}: раскрытие {i+1}/5; измерить зазор на одной и той же отмеченной глубине',direction=direction)
        for direction in ('opening','closing') for i in range(5)]
    for cam in ('front','wrist'):
        result[cam+'_intrinsics'] = [dict(id=f'k{i+1:02}',split='heldout' if i>=18 else 'train',
            instruction=f'Кадр {i+1}/24: отдельная поза мишени; менять наклон, размер в кадре и область изображения') for i in range(24)]
    return result


def initialize(root, calibration, nominal_profile):
    root = Path(root); calibration = Path(calibration); nominal_profile=Path(nominal_profile)
    c=read(calibration); errors=check_calibration(c)
    if errors: raise ValueError('; '.join(errors))
    old=read(nominal_profile)
    root.mkdir(parents=True, exist_ok=False)
    (root/'snapshots').mkdir()
    shutil.copy2(calibration, root/'snapshots/follower.json')
    shutil.copy2(nominal_profile, root/'snapshots/nominal_profile.json')
    board=dict(squares_xy=[7,9],square_length_m=.025,marker_length_m=.018,
               dictionary='DICT_4X4_100',legacy_pattern=False,units='metres')
    cfg=dict(schema='so101_lab_qualification_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        identities_confirmed=False, historical_calibration_equal=c==old.get('follower_calibration'),
        robot={'port':None,'calibration_path':'snapshots/follower.json'},
        snapshots={str(p.relative_to(root)):digest(p) for p in (root/'snapshots').iterdir()},
        cameras={cam:dict(role=cam,device=None,device_identity=None,size_wh=size,fps=30,
            fourcc='MJPG' if cam=='front' else 'YUYV',focus={'mode':None,'evidence':None},board=board)
            for cam,size in [('front',[1280,720]),('wrist',[640,480])]},
        thresholds=dict(max_state_span_deg=.5,max_gripper_span_points=.5,
                        min_static_duration_s=.8,max_frame_age_s=.2,max_camera_skew_s=.1),
        gripper_target=dict(squares_xy=[4,5],square_length_m=.020,marker_length_m=.0144,
                            dictionary='DICT_5X5_100',legacy_pattern=False,units='metres'),
        command_policy='READ_ONLY; commanded actions unavailable in static capture')
    save(root/'config.json',cfg); save(root/'pose_plan.json',plans())
    save(root/'table_target.json',board);save(root/'gripper_target.json',cfg['gripper_target'])
    for name,parent,child in [('base_survey','table_target','base_link'),('marker_survey','gripper_link','gripper_target')]:
        save(root/(name+'.json'),dict(parent_frame=parent,child_frame=child,points=[
            dict(id=chr(65+i),split='train' if i<3 else 'heldout',child_mm=[None]*3,parent_mm=[None]*3,uncertainty_mm=None,description=None)
            for i in range(5)]))
    save(root/'measurements.json',dict(
        scene_fixed=False, board_square_measured_mm=None,board_marker_measured_mm=None,
        gripper_square_measured_mm=None,gripper_marker_measured_mm=None,
        base_origin_description=None,table_axes_description=None,
        base_reference_measurements_mm={}, camera_mount_notes=None,
        jaw_measurement_depth_from_tip_mm=None,jaw_pad_notes=None,
        photos=[], independent_geometry_notes=None,
        note='Fill measured values; do not infer real geometry from FK/nominal profile.'))
    return cfg


def load_session(root):
    root=Path(root);cfg=read(root/'config.json')
    if cfg.get('schema')!='so101_lab_qualification_v1':raise ValueError('unknown session schema')
    for name,sha in cfg['snapshots'].items():
        if digest(root/name)!=sha:raise ValueError('snapshot hash mismatch: '+name)
    return cfg


def focus_reference(focus):
    if focus['mode']=='fixed':return None
    data=focus.get('evidence')
    if isinstance(data,str):
        # Legacy day2_focus emitted repr(dict) with single-quoted keys.
        try:data=json.loads(data.replace("'",'"'))
        except ValueError:raise ValueError('Expected JSON with manual V4L2 focus settings') from None
    if (not isinstance(data,dict) or type(data.get('focus_absolute')) is not int or
            not any(type(data.get(k)) is int and data[k]==0 for k in ('focus_auto','focus_automatic_continuous'))):
        raise ValueError('Expected manual focus_absolute and disabled autofocus')
    return data['focus_absolute']


def check_focus(role,cam,text):
    values={}
    for key in ('focus_auto','focus_automatic_continuous','focus_absolute'):
        match=re.search(r'\b'+key+r'\b[^\n]*\bvalue=(-?\d+)',text)
        if match:values[key]=int(match.group(1))
    auto=[v for k,v in values.items() if k!='focus_absolute']
    if any(auto):raise ValueError(role+': autofocus is enabled')
    expected=focus_reference(cam['focus'])
    if expected is not None and (not auto or values.get('focus_absolute')!=expected):
        raise ValueError(f"{role}: manual focus mismatch, expected {expected}, got {values}")
    return values


def validate_config(cfg):
    if not cfg['identities_confirmed']:raise ValueError('confirm camera/robot identities and fixed focus first')
    if not cfg['robot']['port']:raise ValueError('follower port missing')
    devices=[]
    for cam,c in cfg['cameras'].items():
        if not c['device'] or not c['device_identity']:raise ValueError(cam+': missing identity/device')
        if c['focus']['mode'] not in ('manual','fixed') or not c['focus']['evidence']:raise ValueError(cam+': fixed/manual focus evidence required')
        focus_reference(c['focus'])
        if len(c['size_wh'])!=2 or any(type(x)!=int or x<1 for x in c['size_wh']):raise ValueError('invalid camera dimensions')
        if not isinstance(c['fps'],(int,float)) or not np.isfinite(c['fps']) or c['fps']<=0:raise ValueError('invalid fps')
        devices.append(str(Path(c['device']).resolve()))
    if len(set(devices))!=2:raise ValueError('front/wrist refer to the same device')
    if any(not isinstance(x,(int,float)) or not np.isfinite(x) or x<=0 for x in cfg['thresholds'].values()):raise ValueError('invalid capture thresholds')


def validate_snapshot(cfg, frames, samples, now, require_joints=True):
    threshold=cfg['thresholds']
    if set(frames)-{'front','wrist'} or not frames:raise ValueError('unexpected camera roles')
    times=[]
    for name,value in frames.items():
        rgb=np.asarray(value['rgb']);w,h=cfg['cameras'][name]['size_wh'];t=value['received_s']
        if rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8:raise ValueError('RGB shape/dtype mismatch')
        if not np.isfinite([t,now]).all() or not 0<=now-t<=threshold['max_frame_age_s']:raise ValueError('stale/future camera frame')
        times.append(t)
    if np.ptp(times)>threshold['max_camera_skew_s']:raise ValueError('camera receive skew too large')
    if require_joints:
        if len(samples)<3:raise ValueError('insufficient joint samples')
        q=np.array([s['driver'] for s in samples],float)
        ts=np.array([[s['read_start_s'],s['read_end_s']] for s in samples],float)
        ticks=np.array([s['encoder_positions'] for s in samples],float)
        if q.shape!=(len(samples),6) or ticks.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(ticks).all():raise ValueError('bad joint sample')
        if not np.isfinite(ts).all() or np.any(ts[:,1]<ts[:,0]) or np.any(ts[1:,0]<ts[:-1,1]) or ts[-1,1]>now:raise ValueError('joint time order')
        if ts[-1,1]-ts[0,0]<threshold['min_static_duration_s']:raise ValueError('static interval too short')
        if min(times)<ts[0,0] or max(times)>ts[-1,1]:raise ValueError('images not bracketed by joints')
        span=np.ptp(q,axis=0)
        if np.any(span[:5]>threshold['max_state_span_deg']) or span[5]>threshold['max_gripper_span_points']:raise ValueError('robot moving during snapshot')
        return dict(state_span=span.tolist(),driver_median=np.median(q,axis=0).tolist(),duration_s=float(ts[-1,1]-ts[0,0]))
    if samples:raise ValueError('unexpected joint samples in camera-only capture')
    return {'state_span':None,'driver_median':None}


def training_span_errors(samples):
    train=[r for r in samples if r['split']=='train']
    if len(train)<8:return []
    q=np.array([r['summary']['driver_median'] for r in train],float)
    spread=np.ptp(q,axis=0)[:5]
    return [joint for joint,value in zip(JOINTS,spread) if not np.isfinite(value) or value<10]


def write_snapshot(root,group,pose_id,split,frames,samples,now,annotations):
    root=Path(root);cfg=load_session(root);validate_config(cfg)
    if group not in GROUPS:raise ValueError('unknown group')
    plan={r['id']:r for r in read(root/'pose_plan.json')[group]}
    if pose_id not in plan or split!=plan[pose_id]['split']:raise ValueError('pose/split differs from frozen plan')
    expected={group.split('_')[0]} if group.endswith('_intrinsics') else {'front','wrist'}
    if set(frames)!=expected:raise ValueError('missing camera')
    summary=validate_snapshot(cfg,frames,samples,now,require_joints=not group.endswith('_intrinsics'))
    if group=='gripper':
        width=annotations.get('jaw_width_mm')
        if not isinstance(width,(int,float)) or not np.isfinite(width) or not 0<=width<=150:raise ValueError('measured jaw width required')
    target=root/'captures'/group/pose_id
    if target.exists():raise FileExistsError(target)
    parent=target.parent;parent.mkdir(parents=True,exist_ok=True)
    # Group config is frozen across resumes; changed focus/modes require a new session.
    cfgsha=digest(root/'config.json')
    groupmeta=parent/'config_snapshot.json'
    if groupmeta.exists():
        if read(groupmeta)['config_sha256']!=cfgsha:raise ValueError('config changed during capture group')
    else:save(groupmeta,dict(config_sha256=cfgsha,config=cfg))
    with tempfile.TemporaryDirectory(prefix='.capture-',dir=parent) as tmp:
        tmp=Path(tmp);images={}
        for name,v in frames.items():
            path=tmp/(name+'.png')
            if not cv2.imwrite(str(path),cv2.cvtColor(v['rgb'],cv2.COLOR_RGB2BGR)):raise OSError('PNG write failed')
            images[name]=dict(file=name+'.png',sha256=digest(path),received_s=v['received_s'])
        row=dict(pose_id=pose_id,split=split,group=group,images=images,joint_samples=samples,
                 captured_utc=datetime.now(timezone.utc).isoformat(),snapshot_monotonic_s=now,config_sha256=cfgsha,
                 driver_units=['degrees']*5+['range_0_100'],commanded_action=None,
                 timestamp_kind='software receive, not hardware exposure',summary=summary,annotations=annotations)
        # Exact duplicate camera-only images must not create fake independent calibration views.
        if group.endswith('_intrinsics'):
            camera=next(iter(images))
            for path in parent.glob('*/sample.json'):
                if read(path)['images'][camera]['sha256']==images[camera]['sha256']:raise ValueError('duplicate intrinsic frame')
        if group=='static':
            snapshots=[read(p) for p in parent.glob('*/sample.json')]
            insufficient=training_span_errors(snapshots+[row])
            if insufficient:
                raise ValueError(f'Need >=10 degrees in training poses for {insufficient}')
            for old in snapshots:
                moved=np.max(np.abs(np.array(old['summary']['driver_median'])[:5]-np.array(summary['driver_median'])[:5]))>1
                if moved and any(images[c]['sha256']==old['images'][c]['sha256'] for c in images):
                    raise ValueError('unchanged image after robot moved; inspect frozen camera')
        save(tmp/'sample.json',row)
        tmp.rename(target)
    return row


class Hardware:
    """Uses pinned official cameras and existing read-only StaticJointReader."""
    def __init__(self,root,cfg,roles,read_joints):
        self.stack=ExitStack();self.cameras={};self.reader=None;self.cfg=cfg
        try:
            # Refuse a device already used by another process (teleop, browser, etc.).
            if shutil.which('fuser') is None:raise ValueError('install psmisc (fuser) before hardware capture')
            devices=[cfg['cameras'][r]['device'] for r in roles]+([cfg['robot']['port']] if read_joints else [])
            self.stack.enter_context(lock_paths(devices))
            for device in devices:
                actual=str(Path(device).resolve())
                if not Path(actual).exists():raise ValueError('missing device: '+device)
                if subprocess.run(['fuser','-s',actual],capture_output=True).returncode==0:raise ValueError('device busy: '+device)
            if read_joints:
                from .joints import StaticJointReader
                self.reader=StaticJointReader(dict(port=cfg['robot']['port'],calibration_path=str(Path(root)/cfg['robot']['calibration_path'])))
                self.stack.callback(self.reader.close)
            from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
            from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
            for role in roles:
                c=cfg['cameras'][role]
                camera=OpenCVCamera(OpenCVCameraConfig(index_or_path=Path(c['device']),width=c['size_wh'][0],height=c['size_wh'][1],fps=c['fps'],fourcc=c['fourcc'],color_mode='rgb',rotation=0))
                self.stack.callback(lambda cam=camera:cam.disconnect() if cam.is_connected else None)
                camera.connect();self.cameras[role]=camera
        except BaseException:self.close();raise

    def frame(self,role):
        cam=self.cameras[role]
        if cam.thread is None or not cam.thread.is_alive():raise RuntimeError('camera thread stopped')
        with cam.frame_lock:
            if cam.latest_frame is None or cam.latest_timestamp is None:raise RuntimeError('camera not ready')
            return dict(rgb=cam.latest_frame.copy(),received_s=float(cam.latest_timestamp))

    def snapshot(self):
        samples=[]
        if self.reader:
            for _ in range(11):
                samples.append(self.reader.sample());time.sleep(.1)
        frames={r:self.frame(r) for r in self.cameras}
        if self.reader:samples.append(self.reader.sample())
        return frames,samples,time.perf_counter()

    def close(self):self.stack.close()


def controls(cfg,roles=None):
    result={}
    for role,c in cfg['cameras'].items():
        if roles is not None and role not in roles:continue
        result[role]={}
        for name,options in [('identity',['--all']),('controls',['--list-ctrls']),('formats',['--list-formats-ext'])]:
            p=subprocess.run(['v4l2-ctl','-d',c['device'],*options],capture_output=True,text=True,timeout=10)
            if p.returncode:raise ValueError(role+': '+p.stderr.strip())
            result[role][name]=p.stdout
        result[role]['focus']=check_focus(role,c,result[role]['controls'])
    return result


def preview(hardware,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_GET(self):
            try:
                if self.path.split('?')[0] in ('/front.jpg','/wrist.jpg'):
                    role=self.path.split('?')[0][1:-4];frame=hardware.frame(role)
                    if time.perf_counter()-frame['received_s']>.5:raise ValueError('stale preview')
                    rgb=frame['rgb'];w=min(rgb.shape[1],800)
                    small=cv2.resize(rgb,(w,int(rgb.shape[0]*w/rgb.shape[1])))
                    ok,jpg=cv2.imencode('.jpg',cv2.cvtColor(small,cv2.COLOR_RGB2BGR))
                    if not ok:raise OSError('preview encode')
                    body=jpg.tobytes();kind='image/jpeg'
                else:
                    images=''.join(f'<p>{r}</p><img id="{r}" src="/{r}.jpg" style="max-width:48vw">' for r in hardware.cameras)
                    script=''.join(f"document.getElementById('{r}').src='/{r}.jpg?t='+Date.now();" for r in hardware.cameras)
                    body=('<meta charset="utf-8"><h2>SO101: просмотр. Сохранение — Enter в терминале.</h2>'+images+'<script>setInterval(()=>{'+script+'},500)</script>').encode();kind='text/html; charset=utf-8'
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as e:self.send_error(503,str(e))
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(f'Preview: http://127.0.0.1:{port} (original PNG is saved, preview JPEG is not used)',flush=True)
    return server


def capture(root,group,operator_present,port):
    if not operator_present:raise ValueError('--operator-present required for physical pose changes')
    root=Path(root);cfg=load_session(root);validate_config(cfg)
    roles=[group.split('_')[0]] if group.endswith('_intrinsics') else ['front','wrist']
    hw=Hardware(root,cfg,roles,not group.endswith('_intrinsics'))
    server=None
    try:
        evidence=controls(cfg,roles)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        save(root/'device_checks'/f'{group}_{stamp}.json',evidence)
        server=preview(hw,port)
        for row in read(root/'pose_plan.json')[group]:
            if (root/'captures'/group/row['id']).exists():continue
            print(f"\n{row['id']} [{row['split']}]: {row['instruction']}",flush=True)
            while True:
                answer=input('Enter: capture after holding still; q: finish; s: skip > ').strip().lower()
                if answer=='q':return
                if answer=='s':break
                if answer:continue
                annotations={'direction':row.get('direction'),'note':input('Комментарий (можно пусто): ').strip()}
                if group=='gripper':
                    try:annotations['jaw_width_mm']=float(input('Измеренный зазор, мм (на отмеченной глубине): '))
                    except ValueError:print('Введите число.');continue
                try:
                    annotations['focus']={}
                    for role in roles:
                        cam=cfg['cameras'][role]
                        text=subprocess.run(['v4l2-ctl','-d',cam['device'],'--list-ctrls'],
                                            timeout=10,text=True,capture_output=True,check=True).stdout
                        annotations['focus'][role]=check_focus(role,cam,text)
                    frames,samples,now=hw.snapshot()
                    if group.endswith('_intrinsics'):
                        from .calibration import detect
                        detect(cv2.cvtColor(frames[roles[0]]['rgb'],cv2.COLOR_RGB2GRAY),cfg['cameras'][roles[0]]['board'])
                    elif group=='static':
                        from .calibration import detect
                        front=cv2.cvtColor(frames['front']['rgb'],cv2.COLOR_RGB2GRAY)
                        detect(front,cfg['cameras']['front']['board'])
                        detect(front,cfg['gripper_target'])
                        try:detect(cv2.cvtColor(frames['wrist']['rgb'],cv2.COLOR_RGB2GRAY),cfg['cameras']['wrist']['board'])
                        except ValueError:print('Warning: wrist table target not detected; hand-eye needs >=6 train +3 heldout visible poses.')
                    saved=write_snapshot(root,group,row['id'],row['split'],frames,samples,now,annotations)
                    print('SAVED',group,row['id'],saved['summary'],flush=True);break
                except (ValueError,RuntimeError,TimeoutError) as e:print('NOT SAVED:',e,flush=True)
    finally:
        if server:server.shutdown();server.server_close()
        hw.close()


def intrinsic_views(root,role,output):
    from .calibration import AXES,detect
    root=Path(root);cfg=load_session(root);camera=cfg['cameras'][role];views=[];output=Path(output)
    group=role+'_intrinsics'
    expected={row['id']:row['split'] for row in read(root/'pose_plan.json')[group]}
    for path in sorted((root/'captures'/group).glob('*/sample.json')):
        row=read(path);entry=row['images'][role];file=path.parent/entry['file']
        if digest(file)!=entry['sha256']:raise ValueError('image hash mismatch')
        if row['config_sha256']!=digest(root/'config.json'):raise ValueError('capture config changed')
        import os
        views.append(dict(id=row['pose_id'],pose_id=row['pose_id'],split=row['split'],image=os.path.relpath(file,output.parent),sha256=entry['sha256'],**detect(cv2.imread(str(file)),camera['board'])))
    if {r['pose_id']:r['split'] for r in views}!=expected:
        raise ValueError(f'Incomplete {group} capture. Resume capture before creating views.')
    save(output,dict(optical_axes=AXES,transform_convention='T_A_B maps B to A; metres',size_wh=camera['size_wh'],board=camera['board'],focus=camera['focus'],capture_mode=camera,synthetic=False,views=views))


def check_board_scale(cfg,measurements):
    """Reject wrong units or a print scaled by more than one percent."""
    for prefix,spec in [('board',cfg['cameras']['front']['board']),('gripper',cfg['gripper_target'])]:
        for part in ('square','marker'):
            key=f'{prefix}_{part}_measured_mm'
            value=measurements.get(key)
            nominal=1000*spec[part+'_length_m']
            if (type(value) not in (int,float) or not np.isfinite(value) or value<=0
                    or not np.isclose(value,nominal,rtol=.01,atol=1e-9)):
                raise ValueError(f'{key}: expected {nominal:g} mm within 1%')


def audit(root):
    root=Path(root);errors=[];warnings=[];counts={};cfg=load_session(root)
    try:validate_config(cfg)
    except ValueError as e:errors.append(str(e))
    plan=read(root/'pose_plan.json')
    for group in GROUPS:
        counts[group]={'train':0,'heldout':0};expected={r['id']:r['split'] for r in plan[group]}
        for p in sorted((root/'captures'/group).glob('*/sample.json')):
            r=read(p)
            if r['pose_id'] not in expected or r['split']!=expected[r['pose_id']]:errors.append(str(p)+': pose/split')
            if r['config_sha256']!=digest(root/'config.json'):errors.append(str(p)+': config hash')
            counts[group][r['split']]+=1
            for c,v in r['images'].items():
                file=p.parent/v['file']
                if not file.is_file() or digest(file)!=v['sha256']:errors.append(str(file)+': image hash mismatch')
        for pose in expected:
            if not (root/'captures'/group/pose/'sample.json').is_file():errors.append(f'missing {group}/{pose}')
    m=read(root/'measurements.json')
    try:check_board_scale(cfg,m)
    except ValueError as exc:errors.append(str(exc))
    for key in ['scene_fixed','base_origin_description','table_axes_description','base_reference_measurements_mm','camera_mount_notes','jaw_measurement_depth_from_tip_mm','jaw_pad_notes','photos','independent_geometry_notes']:
        if not m.get(key):errors.append('measurements: '+key+' missing')
    for name in m.get('photos',[]):
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():errors.append('photo missing/outside session: '+name)
    static=[read(p) for p in (root/'captures/static').glob('*/sample.json')]
    insufficient=training_span_errors(static)
    if insufficient:errors.append(f'static: need >=10 degrees in training poses for {insufficient}')
    for cam in ('front','wrist'):
        p=root/'results'/(cam+'_K.json')
        if not p.is_file():errors.append(cam+' intrinsics result missing')
        else:
            k=read(p)
            if k.get('numerical_checks_passed') is not True:errors.append(cam+' intrinsics not passed')
            if k.get('size_wh')!=cfg['cameras'][cam]['size_wh'] or k.get('capture_mode')!=cfg['cameras'][cam]:errors.append(cam+' intrinsics camera/config mismatch')
            source=root/('front_views.json' if cam=='front' else 'wrist_views_intrinsics.json')
            if not source.is_file() or k.get('source_views_sha256')!=digest(source):errors.append(cam+' intrinsics source hash mismatch')
    if not cfg['historical_calibration_equal']:warnings.append('Motor calibration differs from historical dataset; do not apply old mapping blindly.')
    warnings.append('Static capture has no commanded action. Use instrumented reference teleop for requested/sent commands.')
    return dict(status='READY_FOR_GEOMETRY_ANALYSIS' if not errors else 'INCOMPLETE',ready_for_geometry_analysis=not errors,
                hardware_deployment_qualified=False,mechanical_mapping_qualified=False,counts=counts,errors=errors,warnings=warnings)


def seal(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    if output.is_relative_to(root):raise ValueError('archive must be outside session')
    if output.exists():raise FileExistsError(output)
    if any(p.is_symlink() for p in root.rglob('*')):raise ValueError('session contains symlink; copy the evidence files')
    result=audit(root)
    # Staging adds metadata without modifying the source evidence.
    with tempfile.TemporaryDirectory(prefix='so101-seal-') as tmp:
        stage=Path(tmp)/root.name;shutil.copytree(root,stage)
        for name in ['FINAL_AUDIT.json','MANIFEST_SHA256.json']:
            if (stage/name).exists():raise ValueError('reserved archive metadata filename: '+name)
        save(stage/'FINAL_AUDIT.json',result)
        save(stage/'MANIFEST_SHA256.json',{str(p.relative_to(stage)):digest(p) for p in sorted(stage.rglob('*')) if p.is_file()})
        output.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(output,'x:gz') as archive:archive.add(stage,arcname=stage.name)
    return dict(status=result['status'],archive=str(output),sha256=digest(output),bytes=output.stat().st_size)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init');init.add_argument('--session',type=Path,required=True);init.add_argument('--calibration',type=Path,required=True)
    init.add_argument('--nominal-profile',type=Path,default=ROOT/'configs/robot/profile.json')
    config=sub.add_parser('configure');config.add_argument('--session',type=Path,required=True)
    config.add_argument('--follower-port',required=True)
    for cam in ('front','wrist'):
        config.add_argument('--'+cam,required=True);config.add_argument('--'+cam+'-identity',required=True)
        config.add_argument('--'+cam+'-focus-mode',choices=['manual','fixed'],default='manual')
        config.add_argument('--'+cam+'-focus',required=True,help='Evidence of fixed/manual focus; concrete control name/value or fixed-lens evidence')
        config.add_argument('--'+cam+'-size',nargs=2,type=int,default=[1280,720] if cam=='front' else [640,480])
        config.add_argument('--'+cam+'-fps',type=int,default=30);config.add_argument('--'+cam+'-fourcc',default='MJPG' if cam=='front' else 'YUYV')
    config.add_argument('--confirm-identities-and-fixed-focus',action='store_true',required=True)
    cap=sub.add_parser('capture');cap.add_argument('--session',type=Path,required=True);cap.add_argument('--group',choices=GROUPS,required=True)
    cap.add_argument('--operator-present',action='store_true');cap.add_argument('--preview-port',type=int,default=8766)
    pre=sub.add_parser('preflight');pre.add_argument('--session',type=Path,required=True);pre.add_argument('--operator-present',action='store_true');pre.add_argument('--output',type=Path,required=True)
    views=sub.add_parser('intrinsic-views');views.add_argument('--session',type=Path,required=True);views.add_argument('--camera',choices=['front','wrist'],required=True);views.add_argument('--output',type=Path,required=True)
    for command in ('audit','seal'):
        a=sub.add_parser(command);a.add_argument('--session',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='init':print(json.dumps(initialize(a.session,a.calibration,a.nominal_profile),indent=2))
    elif a.command=='configure':
        if (a.session/'captures').exists():raise ValueError('capture already started; create a new session to change config')
        cfg=load_session(a.session);cfg['robot']['port']=a.follower_port;cfg['identities_confirmed']=True
        for cam in ('front','wrist'):
            cfg['cameras'][cam].update(device=getattr(a,cam),device_identity=getattr(a,cam+'_identity'),size_wh=getattr(a,cam+'_size'),fps=getattr(a,cam+'_fps'),fourcc=getattr(a,cam+'_fourcc'),focus=dict(mode=getattr(a,cam+'_focus_mode'),evidence=getattr(a,cam+'_focus')))
            focus=cfg['cameras'][cam]['focus']
            if focus['mode']=='manual':
                focus['evidence']=dict(focus_absolute=focus_reference(focus),focus_automatic_continuous=0)
        validate_config(cfg)
        temp=a.session/'config.json.tmp';save(temp,cfg);temp.replace(a.session/'config.json');print(a.session/'config.json')
    elif a.command=='capture':capture(a.session,a.group,a.operator_present,a.preview_port)
    elif a.command=='preflight':
        if not a.operator_present:raise ValueError('--operator-present required')
        cfg=load_session(a.session);validate_config(cfg)
        hw=Hardware(a.session,cfg,['front','wrist'],True)
        try:
            control=controls(cfg)
            frames,samples,now=hw.snapshot();summary=validate_snapshot(cfg,frames,samples,now)
            result=dict(read_only_connection=True,summary=summary,controls=control,config_sha256=digest(a.session/'config.json'),hardware_deployment_qualified=False)
            save(a.output,result);print(json.dumps(result,indent=2))
        finally:hw.close()
    elif a.command=='intrinsic-views':intrinsic_views(a.session,a.camera,a.output)
    elif a.command=='audit':
        result=audit(a.session);save(a.output,result);print(json.dumps(result,indent=2));return 0 if result['ready_for_geometry_analysis'] else 2
    elif a.command=='seal':print(json.dumps(seal(a.session,a.output),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
