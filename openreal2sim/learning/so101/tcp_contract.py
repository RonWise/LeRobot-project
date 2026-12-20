"""S569 TCP label and IK contract; autonomous policy execution remains gated.

State: six URDF radians in JOINTS order. Action: base-frame XYZ metres,
rotation vector radians, and absolute gripper URDF radians. The fixed expert
TCP has gripper_link axes and the finger midpoint offset at gripper=0.3 rad.
HF RobotKinematics uses *degrees*: conversion is confined to the five arm joints.
Residual/limit checks here do not replace path or collision validation.
"""
from dataclasses import dataclass
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from .contract import JOINTS
from .diagnostics.kinematics import axis_rotations

ARM_JOINTS = JOINTS[:5]


def _finite(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'{name}: expected finite {shape}, got {value.shape}')
    return value


def _pose(value):
    T = _finite(value, (4, 4), 'pose')
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(T[:3, :3])-1) > 1e-6):
        raise ValueError('Expected an SE(3) pose')
    return T


def encode_tcp_action(pose, gripper):
    T = _pose(pose)
    return _finite(np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec(), gripper], (7,), 'action')


def decode_tcp_action(action):
    a = _finite(action, (7,), 'action')
    T = np.eye(4); T[:3, 3] = a[:3]
    T[:3, :3] = Rotation.from_rotvec(a[3:6]).as_matrix()
    return T, float(a[6])


def pose_error(actual, desired):
    """Position norm in metres, full SO(3) geodesic error in radians."""
    return (float(np.linalg.norm(actual[:3, 3]-desired[:3, 3])),
            float(Rotation.from_matrix(actual[:3, :3].T @ desired[:3, :3]).magnitude()))


class URDFKinematics:
    """Double-precision FK independent of both Placo and SAPIEN."""
    def __init__(self, urdf):
        self.urdf = Path(urdf)
        tree = ET.parse(self.urdf)
        joints = list(tree.findall('joint'))
        active = {j.get('name'): j for j in joints if j.get('type') != 'fixed'}
        if set(active) != set(JOINTS):
            raise ValueError(f'Unexpected joints: {list(active)}')
        # XML declaration order is reversed; the data contract is explicit.
        self.joint_names = JOINTS.copy()
        self.limits = np.array([[float(active[name].find('limit').get(k)) for k in ('lower', 'upper')]
                               for name in self.joint_names])
        roots = {v.get('name') for v in tree.findall('link')} - {j.find('child').get('link') for j in joints}
        if len(roots) != 1:
            raise ValueError('Expected one URDF root')
        self.root = roots.pop(); self.chain = []; known = {self.root}
        while joints:
            progress = False
            for j in joints[:]:
                parent = j.find('parent').get('link'); child = j.find('child').get('link')
                if parent not in known:
                    continue
                origin = j.find('origin'); T = np.eye(4)
                if origin is not None:
                    T[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                    T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                axis = None; index = None
                if j.get('type') != 'fixed':
                    if j.get('type') != 'revolute':
                        raise ValueError('Only SO101 revolute/fixed joints supported')
                    axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                    index = JOINTS.index(j.get('name'))
                self.chain.append((parent, child, T, axis, index))
                known.add(child); joints.remove(j); progress = True
            if not progress:
                raise ValueError('Disconnected or cyclic URDF')
        ref = self.links(np.array([0., 0., 0., 0., 0., .3]))
        mid = (ref['finger1_tip'][:3, 3]+ref['finger2_tip'][:3, 3])/2
        self.body_tcp = np.eye(4)
        self.body_tcp[:3, 3] = ref['gripper_link'][:3, :3].T @ (mid-ref['gripper_link'][:3, 3])
        gripper_to_hf = np.linalg.inv(ref['gripper_link']) @ ref['gripper_frame_link']
        self.hf_to_tcp = np.linalg.inv(gripper_to_hf) @ self.body_tcp

    def links(self, qpos):
        q = np.asarray(qpos, dtype=np.float64)
        if q.shape[-1:] != (6,) or not np.isfinite(q).all():
            raise ValueError('Expected finite [...,6] URDF radians')
        ts = {self.root: np.broadcast_to(np.eye(4), q.shape[:-1]+(4, 4)).copy()}
        for parent, child, T, axis, index in self.chain:
            local = np.broadcast_to(T, q.shape[:-1]+(4, 4)).copy()
            if index is not None:
                local[..., :3, :3] = local[..., :3, :3] @ axis_rotations(axis, q[..., index])
            ts[child] = ts[parent] @ local
        return ts

    def tcp(self, qpos):
        return self.links(qpos)['gripper_link'] @ self.body_tcp

    def midpoint(self, qpos):
        links = self.links(qpos)
        return (links['finger1_tip'][..., :3, 3]+links['finger2_tip'][..., :3, 3])/2


class IKFailure(RuntimeError):
    """No checked command is available; caller must not execute a partial result."""


@dataclass
class IKResult:
    qpos: np.ndarray
    iterations: int
    position_error_m: float
    rotation_error_rad: float
    wall_s: float
    approximated: bool = False
    position_residual_m: object = None
    rotation_residual_rad: object = None
    mode: str = 'qualification'


class TCPAdapter:
    def __init__(self, model, hf, *, max_iterations=20, timeout_s=.05,
                 position_tolerance_m=1e-5, rotation_tolerance_rad=1e-4,
                 position_weight=1., orientation_weight=.01, max_joint_step_rad=.25):
        self.model = model; self.hf = hf
        self.max_iterations = max_iterations; self.timeout_s = timeout_s
        self.position_tolerance_m = position_tolerance_m
        self.rotation_tolerance_rad = rotation_tolerance_rad
        self.position_weight = position_weight; self.orientation_weight = orientation_weight
        self.max_joint_step_rad = max_joint_step_rad

    def fk(self, qpos):
        q = _finite(qpos, (6,), 'qpos')
        return self.hf.forward_kinematics(np.rad2deg(q[:5])) @ self.model.hf_to_tcp

    def solve(self, action, measured_qpos):
        target, grip = decode_tcp_action(action)
        measured = _finite(measured_qpos, (6,), 'measured_qpos')
        if not self.model.limits[5, 0] <= grip <= self.model.limits[5, 1]:
            raise IKFailure('Gripper target outside URDF limits; no clipping')
        hf_target = target @ np.linalg.inv(self.model.hf_to_tcp)
        seed = measured[:5].copy(); start = time.perf_counter(); error = (float('inf'),)*2
        for iteration in range(1, self.max_iterations+1):
            # Always start at measured joints, then refine only this solve.
            try:
                # HF v0.4.4 sets q but does not refresh Jacobians inside inverse_kinematics.
                self.hf.forward_kinematics(np.rad2deg(seed))
                solution = self.hf.inverse_kinematics(np.rad2deg(seed), hf_target,
                    position_weight=self.position_weight, orientation_weight=self.orientation_weight)
            except Exception as exc:
                raise IKFailure(f'IK solver failed: {exc}') from exc
            solution = _finite(solution, (5,), 'IK arm solution')
            seed = np.deg2rad(solution); q = np.r_[seed, grip]
            error = pose_error(self.fk(q), target)
            elapsed = time.perf_counter()-start
            if elapsed > self.timeout_s:
                raise IKFailure(f'IK timeout after {iteration} iterations ({elapsed:.4f}s)')
            if error[0] <= self.position_tolerance_m and error[1] <= self.rotation_tolerance_rad:
                if np.any(q < self.model.limits[:, 0]-1e-7) or np.any(q > self.model.limits[:, 1]+1e-7):
                    raise IKFailure('IK result violates URDF limits; no clipping')
                if np.max(np.abs(q[:5]-measured[:5])) > self.max_joint_step_rad:
                    raise IKFailure('IK joint jump exceeds configured per-step bound')
                return IKResult(q, iteration, *error, elapsed)
        raise IKFailure(f'IK residual after {self.max_iterations} iterations: {error}')


class PolicyTCPAdapter(TCPAdapter):
    """Bounded weighted approximation for 5-DOF policy outputs.

    No object/scene input and no target correction. Finds the best checked iterate
    (not a globally optimal projection). Caller must log every result/failure and
    validate the path/collisions before sending qpos to a controller. Tolerances
    are a PROVISIONAL simulation protocol, not hardware-qualified constants.
    """
    def __init__(self,*args,policy_position_tolerance_m=.002,
                 policy_rotation_tolerance_rad=np.deg2rad(5.),**kwargs):
        super().__init__(*args,**kwargs)
        self.policy_position_tolerance_m=policy_position_tolerance_m
        self.policy_rotation_tolerance_rad=policy_rotation_tolerance_rad
        if not (0 < self.position_tolerance_m <= policy_position_tolerance_m
                and 0 < self.rotation_tolerance_rad <= policy_rotation_tolerance_rad
                and self.max_iterations>0 and self.timeout_s>0 and self.max_joint_step_rad>0
                and self.position_weight>0 and self.orientation_weight>0):
            raise ValueError('Invalid policy IK limits/weights')

    def solve(self,action,measured_qpos):
        target,grip=decode_tcp_action(action);measured=_finite(measured_qpos,(6,),'measured_qpos')
        start=time.perf_counter();best=None;seen=[]
        def fail(reason,iteration):
            error=IKFailure('Policy IK '+reason)
            error.diagnostic={'mode':'policy_execution','reason':reason,'iterations':iteration,
                'wall_s':time.perf_counter()-start,'target':np.asarray(action).tolist(),
                'best_position_error_m':None if best is None else best[1].position_error_m,
                'best_rotation_error_rad':None if best is None else best[1].rotation_error_rad}
            raise error
        if not self.model.limits[5,0]<=grip<=self.model.limits[5,1]:fail('gripper_limit',0)
        if np.any(measured<self.model.limits[:,0]-1e-7) or np.any(measured>self.model.limits[:,1]+1e-7):
            fail('measured_state_limits',0)
        seed=measured[:5].copy();hf_target=target@np.linalg.inv(self.model.hf_to_tcp)
        for iteration in range(1,self.max_iterations+1):
            try:
                self.hf.forward_kinematics(np.rad2deg(seed))
                solution=self.hf.inverse_kinematics(np.rad2deg(seed),hf_target,
                    position_weight=self.position_weight,orientation_weight=self.orientation_weight)
                seed=np.deg2rad(_finite(solution,(5,),'IK solution'));q=np.r_[seed,grip]
                actual=self.fk(q);err=pose_error(actual,target)
            except Exception as exc:
                fail('solver_error: '+str(exc),iteration)
            if time.perf_counter()-start>self.timeout_s:fail('timeout',iteration)
            if np.any(q<self.model.limits[:,0]-1e-7) or np.any(q>self.model.limits[:,1]+1e-7):
                seen.append('limits');continue
            if np.max(abs(q[:5]-measured[:5]))>self.max_joint_step_rad:
                seen.append('joint_jump');continue
            result=IKResult(q,iteration,*err,time.perf_counter()-start,
                approximated=err[0]>self.position_tolerance_m or err[1]>self.rotation_tolerance_rad,
                position_residual_m=(actual[:3,3]-target[:3,3]).tolist(),
                rotation_residual_rad=Rotation.from_matrix(target[:3,:3].T@actual[:3,:3]).as_rotvec().tolist(),
                mode='policy_execution')
            score=self.position_weight*err[0]**2+self.orientation_weight*err[1]**2
            if err[0]<=self.policy_position_tolerance_m and err[1]<=self.policy_rotation_tolerance_rad:
                if best is None or score<best[0]:best=(score,result)
                if not result.approximated:return result
        if best is None:fail('residual_or_limits: '+','.join(sorted(set(seen))),self.max_iterations)
        result=best[1];result.iterations=self.max_iterations;result.wall_s=time.perf_counter()-start
        return result
