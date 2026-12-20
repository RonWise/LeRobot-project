"""Export NEW OpenReal2Sim scene plus wrist sensor override; preserve frozen scenes."""
import copy
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .calibration import camera, rigid, save, read, digest
from .geometry_reuse import convert_camera_pose


def mat2quat(matrix):
    return np.roll(Rotation.from_matrix(matrix).as_quat(), 1)


def export_scene(scene,front_k,front_pose,wrist_k,wrist_pose,T_world_base):
    for pose,parent in [(front_pose,'base_link'),(wrist_pose,'gripper_link')]:
        if pose.get('parent_frame')!=parent or not pose.get('numerical_checks_passed'):raise ValueError('pose not numerically validated / wrong parent')
    for k in [front_k,wrist_k]:
        if not k.get('numerical_checks_passed'):raise ValueError('intrinsics not numerically validated')
    k,_=camera(front_k);wk,_=camera(wrist_k)
    world=rigid(T_world_base)@rigid(front_pose['T_parent_optical'])
    ros=convert_camera_pose(world,'cv','ros')
    result=copy.deepcopy(scene)
    result['camera']={'width':front_k['size_wh'][0],'height':front_k['size_wh'][1],
        'fx':float(k[0,0]),'fy':float(k[1,1]),'cx':float(k[0,2]),'cy':float(k[1,2]),
        'camera_opencv_to_world':world.tolist(),'camera_position':world[:3,3].tolist(),
        'camera_heading_wxyz':mat2quat(ros[:3,:3]).tolist()}
    w=convert_camera_pose(rigid(wrist_pose['T_parent_optical']),'cv','ros')
    override={'uid':'wrist_camera','mount_link':'gripper_link','pose_wxyz':np.r_[w[:3,3],mat2quat(w[:3,:3])].tolist(),
              'width':wrist_k['size_wh'][0],'height':wrist_k['size_wh'][1],'intrinsic':wk.tolist()}
    result['laboratory_calibration']={'status':'PROVISIONAL','input_images':'undistort raw RGB to same K; no crop/resize/roll',
                                    'front_intrinsics':front_k,'wrist_intrinsics':wrist_k,'wrist_sensor_override':override}
    return result


def runtime_overrides(exported_scene):
    # Import only in simulation; the notebook CPU toolkit does not depend on SAPIEN.
    import sapien
    w=exported_scene['laboratory_calibration']['wrist_sensor_override']
    return {'wrist_camera':{'pose':sapien.Pose(w['pose_wxyz'][:3],w['pose_wxyz'][3:]),
                            'width':w['width'],'height':w['height'],'fov':None,'intrinsic':np.array(w['intrinsic'])}}


def undistort(image,calib):
    k,d=camera(calib)
    if list(image.shape[1::-1])!=calib['size_wh']:raise ValueError('resolution mismatch')
    return cv2.undistort(image,k,d,None,k)
