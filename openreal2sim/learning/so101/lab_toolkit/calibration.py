"""OpenCV calibration solvers with explicit frames, split integrity and diagnostics."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

AXES = 'x_right_y_down_z_forward'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(value,f,indent=2,allow_nan=False); f.write('\n')


def rigid(value):
    t=np.asarray(value,dtype=float)
    if t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1],atol=1e-9):
        raise ValueError('expected finite homogeneous transform T_A_B (B to A), metres')
    if not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6) or abs(np.linalg.det(t[:3,:3])-1)>1e-6:
        raise ValueError('rotation must be proper, not reflection/scale')
    return t


def transform(rvec,tvec):
    t=np.eye(4); t[:3,:3]=cv2.Rodrigues(np.asarray(rvec,dtype=float))[0];t[:3,3]=np.asarray(tvec).ravel()
    return rigid(t)


def board(spec):
    if spec.get('units')!='metres' or spec.get('legacy_pattern') is not False:
        raise ValueError('explicit metric size and current OpenCV ChArUco pattern required')
    sx,sy=spec['squares_xy']; sl,ml=spec['square_length_m'],spec['marker_length_m']
    if sx<4 or sy<4 or not 0<ml<sl: raise ValueError('invalid board dimensions')
    dictionary=cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,spec['dictionary']))
    b=cv2.aruco.CharucoBoard((sx,sy),sl,ml,dictionary); b.setLegacyPattern(False)
    return b


def detect(image_bgr,spec):
    b=board(spec)
    corners,ids,_,_=cv2.aruco.CharucoDetector(b).detectBoard(image_bgr)
    if ids is None or len(ids)<8 or b.checkCharucoCornersCollinear(ids):
        raise ValueError('need >=8 detected, non-collinear ChArUco corners')
    obj,img=b.matchImagePoints(corners,ids)
    return {'object_points':obj.reshape(-1,3).tolist(),'image_points':img.reshape(-1,2).tolist(),
            'charuco_ids':ids.ravel().tolist()}


def points(view):
    obj=np.asarray(view['object_points'],np.float32).reshape(-1,3)
    img=np.asarray(view['image_points'],np.float32).reshape(-1,2)
    if len(obj)!=len(img) or len(obj)<8 or not np.isfinite(obj).all() or not np.isfinite(img).all():
        raise ValueError('invalid point correspondences')
    if np.linalg.matrix_rank(obj-obj.mean(0),tol=1e-6)<2: raise ValueError('collinear target points')
    return obj,img


def load_views(path):
    path=Path(path); data=read(path)
    if data.get('optical_axes')!=AXES or data.get('transform_convention')!='T_A_B maps B to A; metres':
        raise ValueError('coordinate conventions missing or wrong')
    # Re-detect saved originals; reject edited/cross-mode frames, retain train/heldout split.
    for v in data['views']:
        if 'image' in v:
            p=path.parent/v['image']
            if digest(p)!=v['sha256']: raise ValueError('image SHA256 mismatch')
            image=cv2.imread(str(p))
            if image is None or list(image.shape[1::-1])!=data['size_wh']: raise ValueError('image resolution mismatch')
            v.update(detect(image,data['board']))
    split_views(data)
    return data


def split_views(data,min_train=1,min_holdout=1):
    views=data['views']; ids=[v['id'] for v in views]
    if len(set(ids))!=len(ids): raise ValueError('duplicate view IDs / split leakage')
    hashes=[v['sha256'] for v in views if 'sha256' in v]
    if len(set(hashes))!=len(hashes): raise ValueError('duplicate images / split leakage')
    if any(v.get('split') not in ['train','heldout'] for v in views): raise ValueError('explicit train/heldout split required')
    train=[v for v in views if v['split']=='train']; test=[v for v in views if v['split']=='heldout']
    if len(train)<min_train or len(test)<min_holdout: raise ValueError('insufficient train/heldout views')
    return train,test


def camera(c):
    if c.get('optical_axes')!=AXES or c.get('model')!='opencv_pinhole': raise ValueError('unsupported optical convention/model')
    k=np.asarray(c['K'],float);d=np.asarray(c['distortion'],float)
    if k.shape!=(3,3) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.allclose(k[2],[0,0,1]):
        raise ValueError('invalid K')
    if d.size not in [4,5,8,12,14] or not np.isfinite(d).all(): raise ValueError('invalid distortion')
    return k,d


def project(obj,t,k,d):
    t=rigid(t)
    if np.any((obj@t[:3,:3].T+t[:3,3])[:,2]<=0): raise ValueError('target behind optical camera')
    return cv2.projectPoints(obj,cv2.Rodrigues(t[:3,:3])[0],t[:3,3],k,d)[0].reshape(-1,2)


def pnp(obj,img,k,d):
    ok,r,t=cv2.solvePnP(obj,img,k,d,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: raise ValueError('solvePnP failed')
    pose=transform(r,t); project(obj,pose,k,d)
    return pose


def rmse(a,b): return float(np.sqrt(np.mean(np.sum((np.asarray(a)-b)**2,axis=-1))))


def intrinsics(data,max_rmse_px=2.0):
    if not np.isfinite(max_rmse_px) or max_rmse_px<=0:raise ValueError("invalid tolerance")
    train,test=split_views(data,8,3)
    op,ip=zip(*(points(v) for v in train))
    # Reject identical image geometry before optimization.
    signatures=np.array([np.r_[x.mean(0),x.std(0)] for x in ip])
    if np.max(np.std(signatures,axis=0))<2: raise ValueError('insufficient view diversity')
    error,k,d,rvecs,tvecs=cv2.calibrateCamera(list(op),list(ip),tuple(data['size_wh']),None,None)
    normals=np.array([cv2.Rodrigues(r)[0][:,2] for r in rvecs])
    if np.linalg.svd(normals-normals.mean(0),compute_uv=False)[1]<.08:
        raise ValueError('insufficient tilt diversity for intrinsics')
    result={'kind':'intrinsics','model':'opencv_pinhole','optical_axes':AXES,'size_wh':data['size_wh'],
            'K':k.tolist(),'distortion':d.ravel().tolist(),'train_rms_px':float(error),
            'train_ids':[v['id'] for v in train],'heldout_ids':[v['id'] for v in test],
            'hardware_status':'NOT_RUN' if data.get('synthetic') else 'PROVISIONAL',
            'max_rmse_px':max_rmse_px,'focus':data.get('focus'),'capture_mode':data.get('capture_mode')}
    camera(result)
    result['heldout']=validate_intrinsics(data,result)
    result['numerical_checks_passed']=error<=max_rmse_px and max(x['rmse_px'] for x in result['heldout'])<=max_rmse_px
    if not result['numerical_checks_passed']: raise ValueError('intrinsic reprojection threshold exceeded')
    return result


def validate_intrinsics(data,calib):
    k,d=camera(calib)
    if data['size_wh']!=calib['size_wh']: raise ValueError('calibration/capture resolution mismatch')
    _,test=split_views(data)
    result=[]
    for v in test:
        obj,img=points(v)
        # Image was excluded from K fit; reserve corner subset even from pose fitting.
        fit=np.arange(len(obj))%3!=0; hold=~fit
        t=pnp(obj[fit],img[fit],k,d)
        result.append({'id':v['id'],'rmse_px':rmse(project(obj[hold],t,k,d),img[hold]),
                       'pose_fit_corners':int(fit.sum()),'test_corners':int(hold.sum())})
    return result


def external(data,calib,max_rmse_px=2.0):
    if not np.isfinite(max_rmse_px) or max_rmse_px<=0:raise ValueError("invalid tolerance")
    train,test=split_views(data,2,1); k,d=camera(calib)
    if data['size_wh']!=calib['size_wh']: raise ValueError('resolution mismatch')
    def world(v):
        obj,img=points(v);t=rigid(v['T_base_target'])
        return (obj@t[:3,:3].T+t[:3,3]).astype(np.float32),img
    all_obj,all_img=zip(*(world(v) for v in train))
    t_cam_base=pnp(np.concatenate(all_obj),np.concatenate(all_img),k,d)
    errors=[{'id':v['id'],'split':v['split'],'rmse_px':rmse(project(world(v)[0],t_cam_base,k,d),world(v)[1])} for v in data['views']]
    if max(x['rmse_px'] for x in errors)>max_rmse_px: raise ValueError('external reprojection inconsistent with base/target frame')
    return {'kind':'external','parent_frame':'base_link','optical_axes':AXES,
            'T_parent_optical':np.linalg.inv(t_cam_base).tolist(),'errors':errors,'max_rmse_px':max_rmse_px,
            'hardware_status':'NOT_RUN' if data.get('synthetic') else 'PROVISIONAL','numerical_checks_passed':True}


def excitation(ts):
    rotations=np.array([cv2.Rodrigues(ts[0][:3,:3].T@t[:3,:3])[0].ravel() for t in ts[1:]])
    if len(rotations)<3 or np.linalg.svd(rotations,compute_uv=False)[1]<.1:
        raise ValueError('hand-eye requires rotations about at least two axes')


def wrist(data,calib,max_translation_m=.005,max_rotation_deg=2.0,max_rmse_px=2.0):
    if not all(np.isfinite([max_translation_m,max_rotation_deg,max_rmse_px])) or min(max_translation_m,max_rotation_deg,max_rmse_px)<=0:raise ValueError("invalid tolerance")
    train,test=split_views(data,6,3);k,d=camera(calib)
    if data['size_wh']!=calib['size_wh']: raise ValueError('resolution mismatch')
    gs=[rigid(v['T_base_gripper']) for v in train];excitation(gs)
    cs=[pnp(*points(v),k,d) for v in train]
    r,t=cv2.calibrateHandEye([g[:3,:3] for g in gs],[g[:3,3] for g in gs],
                            [c[:3,:3] for c in cs],[c[:3,3] for c in cs],method=cv2.CALIB_HAND_EYE_PARK)
    x=rigid(np.block([[r,np.asarray(t).reshape(3,1)],[np.array([[0.,0.,0.,1.]])]]))
    # Board is fixed; use a train-only anchor, never tune X or anchor on heldout.
    anchor=gs[0]@x@cs[0];rows=[]
    for v in data['views']:
        g=rigid(v['T_base_gripper']);c=pnp(*points(v),k,d);a=g@x@c
        rot=float(np.linalg.norm(cv2.Rodrigues(anchor[:3,:3].T@a[:3,:3])[0])*180/np.pi)
        trans=float(np.linalg.norm(anchor[:3,3]-a[:3,3]));obj,img=points(v)
        reproj=rmse(project(obj,np.linalg.inv(g@x)@anchor,k,d),img)
        rows.append({'id':v['id'],'split':v['split'],'translation_error_m':trans,'rotation_error_deg':rot,'rmse_px':reproj})
    if any(r['translation_error_m']>max_translation_m or r['rotation_error_deg']>max_rotation_deg or r['rmse_px']>max_rmse_px for r in rows):
        raise ValueError('hand-eye inconsistent: moving board, bad mapping/conventions, or excessive noise')
    return {'kind':'wrist','parent_frame':'gripper_link','optical_axes':AXES,'T_parent_optical':x.tolist(),
            'T_base_target_train_anchor':anchor.tolist(),'errors':rows,'numerical_checks_passed':True,
            'thresholds':{'translation_m':max_translation_m,'rotation_deg':max_rotation_deg,'rmse_px':max_rmse_px},
            'hardware_status':'NOT_RUN' if data.get('synthetic') else 'PROVISIONAL'}


def validate_pose(data,calib,pose):
    k,d=camera(calib)
    if data['size_wh']!=calib['size_wh']:raise ValueError('resolution mismatch')
    _,heldout=split_views(data);rows=[];x=rigid(pose['T_parent_optical'])
    for v in heldout:
        obj,img=points(v)
        if pose['kind']=='external':target=np.linalg.inv(x)@rigid(v['T_base_target'])
        elif pose['kind']=='wrist':target=np.linalg.inv(rigid(v['T_base_gripper'])@x)@rigid(pose['T_base_target_train_anchor'])
        else:raise ValueError('unknown pose kind')
        rows.append({'id':v['id'],'rmse_px':rmse(project(obj,target,k,d),img)})
    return rows
