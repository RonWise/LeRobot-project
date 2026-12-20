"""OpenReal2Sim camera frames and URDF forward kinematics using SciPy."""

import numpy as np

from scipy.spatial.transform import Rotation


NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']

def convert_camera_pose(pose, in_type, out_type):
    """
    Convert camera pose between different coordinate conventions.

    Args:
        pose: 4x4 pose matrix
        in_type: Input convention ("cv", "gl", "blender", "ros")
        out_type: Output convention ("cv", "gl", "blender", "ros")

    Returns:
        4x4 pose matrix in output convention
    """
    accepted_types = ["cv", "gl", "blender", "ros"]

    assert in_type in accepted_types, f"Input type {in_type} not in {accepted_types}"
    assert out_type in accepted_types, f"Output type {out_type} not in {accepted_types}"

    if in_type == "blender":
        in_type = "gl"
    if out_type == "blender":
        out_type = "gl"

    if in_type == out_type:
        return pose

    if (in_type == "cv" and out_type == "gl") or (in_type == "gl" and out_type == "cv"):
        return pose @ np.array(
            [
                [1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1],
            ]
        )
    elif in_type == "ros" and out_type == "cv":
        return pose @ np.array(
            [
                [0, 0, 1, 0],
                [-1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, 0, 1],
            ]
        )
    elif in_type == "cv" and out_type == "ros":
        # Inverse of ros -> cv
        return pose @ np.array(
            [
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
            ]
        )
    else:
        raise NotImplementedError(
            f"Conversion from {in_type} -> {out_type} is not implemented!"
        )

def origin(element):
    o=element.find('origin'); t=np.eye(4)
    if o is not None:
        t[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
        t[:3,:3]=Rotation.from_euler('xyz', np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return t

def fk(tree,q):
    todo=list(tree.findall('joint'))
    roots={e.get('name') for e in tree.findall('link')}-{j.find('child').get('link') for j in todo}
    assert len(roots)==1
    ts={roots.pop():np.eye(4)}
    while todo:
        progressed=False
        for j in todo[:]:
            parent=j.find('parent').get('link')
            if parent not in ts: continue
            t=origin(j)
            if j.get('name') in NAMES:
                axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                angle = q[NAMES.index(j.get('name'))]
                t[:3,:3] = t[:3,:3] @ Rotation.from_rotvec(axis * angle / np.linalg.norm(axis)).as_matrix()
            ts[j.find('child').get('link')]=ts[parent]@t
            todo.remove(j); progressed=True
        assert progressed
    return ts
