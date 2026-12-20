"""Measured joint mapping; official Feetech bus for operator-held static observations."""
import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import linregress
from .calibration import read,save,digest,rigid
from .geometry_reuse import fk,NAMES


def fit_mapping(samples,max_error_rad=.02,max_width_error_mm=1.0):
    if not all(np.isfinite([max_error_rad,max_width_error_mm])) or min(max_error_rad,max_width_error_mm)<=0:raise ValueError("invalid tolerances")
    train=[s for s in samples if s['split']=='train'];held=[s for s in samples if s['split']=='heldout']
    if len(train)<6 or len(held)<3 or len({s['pose_id'] for s in samples})!=len(samples):
        raise ValueError('need >=6 train +3 independent heldout poses with unique IDs')
    if any(s['split'] not in ['train','heldout'] for s in samples):raise ValueError('bad split')
    if any(s.get('driver_units')!=['degrees']*5+['range_0_100'] for s in samples):raise ValueError('wrong driver units')
    x=np.array([s['driver'] for s in train],float);y=np.array([s['observed_urdf_rad'] for s in train],float)
    hx=np.array([s['driver'] for s in held],float);hy=np.array([s['observed_urdf_rad'] for s in held],float)
    if x.shape!=(len(train),6) or y.shape!=x.shape or hx.shape!=(len(held),6) or hy.shape!=hx.shape or not all(np.isfinite(a).all() for a in [x,y,hx,hy]):raise ValueError('bad joint observations')
    if np.any(np.ptp(x[:,:5],axis=0)<20) or np.ptp(x[:,5])<30:raise ValueError('insufficient observed joint ranges')
    if np.any(x[:,5]<0) or np.any(x[:,5]>100):raise ValueError('gripper percent out of range')
    rows=[]
    for i,name in enumerate(NAMES):
        slope=linregress(x[:,i],y[:,i]).slope
        if i<5:
            if abs(abs(slope)/(np.pi/180)-1)>.05:raise ValueError('body slope differs from signed degree/radian conversion')
            slope=float(np.sign(slope)*np.pi/180)
        if abs(slope)<1e-6:raise ValueError('non-invertible mapping')
        offset=float(np.mean(y[:,i]-slope*x[:,i]))
        errors=np.r_[y[:,i]-(slope*x[:,i]+offset),hy[:,i]-(slope*hx[:,i]+offset)]
        if max(abs(errors))>max_error_rad:raise ValueError('joint mapping error exceeds threshold')
        rows.append({'name':name,'scale_rad_per_driver_unit':float(slope),'offset_rad':offset,
                     'valid_driver_range':[float(x[:,i].min()),float(x[:,i].max())],
                     'max_abs_error_rad':float(max(abs(errors)))})
    # Aperture is independently measured; do not equate motor percentage with mm.
    widths=np.array([s['jaw_width_mm'] for s in train],float)
    order=np.argsort(x[:,5]);gx=x[order,5];gy=widths[order]
    if not np.isfinite(gy).all() or np.any(gy<0) or np.any(np.diff(gx)<=0) or not (np.all(np.diff(gy)>0) or np.all(np.diff(gy)<0)):
        raise ValueError('aperture samples must be unique and strictly monotonic')
    interp=PchipInterpolator(gx,gy,extrapolate=False)
    width_errors=interp(hx[:,5])-np.array([s['jaw_width_mm'] for s in held])
    if not np.isfinite(width_errors).all() or max(abs(width_errors))>max_width_error_mm:raise ValueError('heldout aperture mapping failed')
    for s in held:
        if np.any(np.array(s['driver'])<x.min(0)) or np.any(np.array(s['driver'])>x.max(0)):raise ValueError('heldout outside observed validity range')
    return {'schema':'so101_measured_mapping_v1','status':'PROVISIONAL','joints':rows,
            'jaw_width_curve':{'driver':gx.tolist(),'width_mm':gy.tolist(),'method':'scipy.PchipInterpolator'},
            'heldout_max_width_error_mm':float(max(abs(width_errors))),'software_limits':None,'physical_limits':None,
            'controller_parameters':None,'numerical_checks_passed':True,'train_ids':[s['pose_id'] for s in train],
            'heldout_ids':[s['pose_id'] for s in held],'thresholds':{'joint_rad':max_error_rad,'aperture_mm':max_width_error_mm},
            'directions_observed':sorted(set(s.get('direction','unknown') for s in samples)),
            'directional_residuals_rad':{direction:float(max(np.max(np.abs(np.array(s['observed_urdf_rad'])-np.array([r['scale_rad_per_driver_unit'] for r in rows])*np.array(s['driver'])-np.array([r['offset_rad'] for r in rows]))) for s in samples if s.get('direction','unknown')==direction)) for direction in set(s.get('direction','unknown') for s in samples)},
            'note':'Observed validity range is NOT an authorized command limit; inspect direction-dependent residuals.'}


def convert(values,mapping,inverse=False):
    if not mapping.get('numerical_checks_passed'):raise ValueError('unvalidated mapping')
    if [r['name'] for r in mapping['joints']]!=NAMES:raise ValueError('joint ordering')
    a=np.asarray(values,float)
    if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError('expected six finite values')
    scale=np.array([r['scale_rad_per_driver_unit'] for r in mapping['joints']]);off=np.array([r['offset_rad'] for r in mapping['joints']])
    if not np.isfinite(scale).all() or not np.isfinite(off).all() or np.any(abs(scale)<1e-8):raise ValueError('invalid mapping')
    driver=(a-off)/scale if inverse else a
    ranges=np.array([r['valid_driver_range'] for r in mapping['joints']])
    if np.any(driver<ranges[:,0]-1e-9) or np.any(driver>ranges[:,1]+1e-9):raise ValueError('outside measured validity range; no extrapolation')
    return driver if inverse else scale*a+off


def kinematics(q,urdf):
    links=fk(ET.parse(urdf).getroot(),q)
    grip=links['gripper_link'];tcp=grip.copy()
    tcp[:3,3]=(links['finger1_tip'][:3,3]+links['finger2_tip'][:3,3])/2
    return grip,tcp


def qualify_fk(samples,mapping,urdf):
    results=[]
    for s in samples:
        grip,tcp=kinematics(convert(s['driver'],mapping),urdf)
        row={'pose_id':s['pose_id'],'T_base_gripper':grip.tolist(),'T_base_tcp':tcp.tolist()}
        if 'observed_T_base_gripper' in s:
            import cv2
            obs=rigid(s['observed_T_base_gripper']);row['gripper_translation_error_m']=float(np.linalg.norm(grip[:3,3]-obs[:3,3]))
            row['gripper_rotation_error_deg']=float(np.linalg.norm(cv2.Rodrigues(obs[:3,:3].T@grip[:3,:3])[0])*180/np.pi)
        if 'observed_tcp_base_m' in s:row['tcp_error_m']=float(np.linalg.norm(tcp[:3,3]-np.asarray(s['observed_tcp_base_m'])))
        results.append(row)
    return {'status':'PROVISIONAL','urdf_sha256':digest(urdf),'poses':results,
            'independent_gripper_observations':sum('gripper_translation_error_m' in r for r in results),
            'independent_tcp_observations':sum('tcp_error_m' in r for r in results)}


class StaticJointReader:
    """Only handshake, calibration reads and Present_Position; no torque/config/target writes."""
    def __init__(self,cfg):
        from lerobot.motors import Motor,MotorCalibration,MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
        calibration=read(cfg['calibration_path'])
        from ..laboratory.session import check_calibration
        if check_calibration(calibration):raise ValueError('invalid calibration file')
        self.bus=FeetechMotorsBus(cfg['port'],{j:Motor(i,'sts3215',MotorNormMode.DEGREES if i<6 else MotorNormMode.RANGE_0_100) for i,j in enumerate(NAMES,1)},
                                  {j:MotorCalibration(**v) for j,v in calibration.items()})
        try:
            self.bus.connect()
            if not self.bus.is_calibrated:raise ValueError('motor calibration differs from file; use official calibration workflow')
        except BaseException:self.close();raise
    def sample(self):
        start=time.perf_counter();raw=self.bus.sync_read('Present_Position',normalize=False);end=time.perf_counter()
        norm=self.bus._normalize({i:raw[j] for i,j in enumerate(NAMES,1)})
        return {'read_start_s':start,'read_end_s':end,'encoder_positions':[raw[j] for j in NAMES],
                'driver':[norm[i] for i in range(1,7)],'driver_units':['degrees']*5+['range_0_100']}
    def close(self):
        if self.bus.is_connected:self.bus.disconnect(disable_torque=False)


def record_main():
    p=argparse.ArgumentParser(description='Record operator-held static joint samples; never moves robot')
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--operator-present',action='store_true');args=p.parse_args()
    if not args.operator_present:p.error('operator must supervise physical pose changes')
    with args.output.open('x') as f:
        reader=StaticJointReader(read(args.config))
        try:
            while True:
                pose=input('Pose ID (empty = stop): ').strip()
                if not pose:break
                split=input('train or heldout: ').strip()
                observed=json.loads(input('Independently observed six URDF joint angles [radians]: '))
                width=float(input('Measured jaw aperture [mm]: '))
                direction=input('gripper direction opening/closing: ').strip()
                if split not in ['train','heldout'] or len(observed)!=6:raise ValueError('invalid annotation')
                row={'pose_id':pose,'split':split,'observed_urdf_rad':observed,'jaw_width_mm':width,'direction':direction,**reader.sample()}
                observed_grip=input('Optional independently measured T_base_gripper 4x4 JSON (empty = unavailable): ').strip()
                observed_tcp=input('Optional independently measured TCP [x,y,z] metres (empty = unavailable): ').strip()
                if observed_grip:row['observed_T_base_gripper']=rigid(json.loads(observed_grip)).tolist()
                if observed_tcp:
                    xyz=np.asarray(json.loads(observed_tcp),float)
                    if xyz.shape!=(3,) or not np.isfinite(xyz).all():raise ValueError('invalid independent TCP')
                    row['observed_tcp_base_m']=xyz.tolist()
                f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        finally:reader.close()
