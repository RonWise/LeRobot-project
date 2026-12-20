"""Offline URDF FK for diagnostic measurements only; never imported by inference."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from ..contract import JOINTS

ROOT=Path(__file__).resolve().parents[4]


def axis_rotations(axis, angles):
    axis=np.asarray(axis,dtype=np.float64);axis=axis/np.linalg.norm(axis)
    x,y,z=axis;skew=np.asarray([[0,-z,y],[z,0,-x],[-y,x,0]])
    angles=np.asarray(angles,dtype=np.float64)
    return np.eye(3)+np.sin(angles)[...,None,None]*skew+(1-np.cos(angles))[...,None,None]*(skew@skew)


def tcp_positions(qpos, urdf=None):
    qpos=np.asarray(qpos,dtype=np.float64)
    original=qpos.shape[:-1];q=qpos.reshape(-1,6);n=len(q)
    tree=ET.parse(urdf or ROOT/'assets/robots/so101/so101.urdf')
    joints=list(tree.findall('joint'))
    root=(set(x.get('name') for x in tree.findall('link'))-{x.find('child').get('link') for x in joints}).pop()
    transforms={root:np.broadcast_to(np.eye(4),(n,4,4)).copy()}
    while joints:
        progress=False
        for j in joints[:]:
            parent=j.find('parent').get('link')
            if parent not in transforms:continue
            origin=j.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
            local=np.broadcast_to(np.eye(4),(n,4,4)).copy();local[:,:3,3]=xyz;local[:,:3,:3]=axis_rotations([0,0,1],rpy[2])@axis_rotations([0,1,0],rpy[1])@axis_rotations([1,0,0],rpy[0])
            if j.get('type')=='revolute':
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');angle=q[:,JOINTS.index(j.get('name'))]
                local[:,:3,:3]=local[:,:3,:3]@axis_rotations(axis,angle)
            transforms[j.find('child').get('link')]=transforms[parent]@local
            joints.remove(j);progress=True
        if not progress:raise ValueError('Disconnected URDF')
    return ((transforms['finger1_tip'][:,:3,3]+transforms['finger2_tip'][:,:3,3])/2).reshape(original+(3,))
