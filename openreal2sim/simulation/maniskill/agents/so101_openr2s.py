"""SO-101 port for vendored ManiSkill b19; simulation units are radians.

Derived from Squint envs/robot/so101.py at 15e16f20ac15dfce1d2984a3b42432fef103c9d6.
Copyright (c) 2026 Abdulaziz Almuzairee, MIT; see assets/robots/so101/LICENSE.squint.
Asset origins and hashes: assets/robots/so101/provenance.json.
Gains, contact parameters and wrist camera geometry are PROVISIONAL.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sapien
import torch

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers.pd_joint_pos import PDJointPosController, PDJointPosControllerConfig
from mani_skill.agents.controllers.pd_ee_pose import PDEEPoseController, PDEEPoseControllerConfig, PDEEPosController, PDEEPosControllerConfig
from openreal2sim.simulation.maniskill.agents.rc5_hand_adapter import RCPresetHandControllerConfig
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.structs.pose import Pose


class SO101JointPositionController(PDJointPosController):
    """Absolute joint targets with explicit limits and pre-step diagnostics."""

    def set_action(self, action):
        action = torch.as_tensor(action, device=self.device, dtype=self.qpos.dtype)
        if not torch.isfinite(action).all():
            raise ValueError('SO-101 joint command must be finite')
        self._preprocess_action(action)
        self.measured_state = self.qpos.clone()
        self.commanded_action = action.clone()
        limits = self.articulation.get_qlimits()[:, self.active_joint_indices]
        self.applied_action = torch.maximum(torch.minimum(action, limits[..., 1]), limits[..., 0])
        self.clipping_flag = self.commanded_action != self.applied_action
        super().set_action(self.applied_action)


@dataclass
class SO101JointPositionControllerConfig(PDJointPosControllerConfig):
    controller_cls = SO101JointPositionController


class SO101BoundedIKTargets:
    def set_drive_targets(self, targets):
        if not torch.isfinite(targets).all():
            raise ValueError('Nonfinite SO-101 teleop IK target')
        limits = self.articulation.get_qlimits()[:, self.active_joint_indices]
        targets = torch.maximum(torch.minimum(targets, self.qpos + .15), self.qpos - .15)
        targets = torch.maximum(torch.minimum(targets, limits[..., 1]), limits[..., 0])
        self._target_qpos = targets
        super().set_drive_targets(targets)


class SO101TeleopEEController(SO101BoundedIKTargets, PDEEPoseController):
    """Optional bounded 6D differential IK; five arm joints approximate a pose."""


class SO101PositionController(SO101BoundedIKTargets, PDEEPosController):
    """XYZ-only damped Jacobian IK at the measured finger midpoint.

    Explicit position solve on CPU and GPU; avoids the upstream config-type
    check and CPU pose-IK fallback. Finger articulation is measured, not fixed.
    """
    position_only = True

    def _initialize_joints(self):
        super()._initialize_joints()
        if not self.kinematics.use_gpu_ik:
            # The PyTorch chain also runs on CPU; do not call CPU full-pose IK.
            self.kinematics._setup_gpu()

    @property
    def ee_pose(self):
        links=self.articulation.links_map
        point=(links['finger1_tip'].pose.p+links['finger2_tip'].pose.p)/2
        return Pose.create_from_pq(point,links['gripper_link'].pose.q)

    @property
    def ee_pos(self):
        return self.ee_pose.p

    def set_action(self, action):
        action=torch.as_tensor(action,device=self.device,dtype=self.qpos.dtype)
        if not torch.isfinite(action).all():raise ValueError('SO-101 XYZ command must be finite')
        action=self._preprocess_action(action)
        action=action.clamp(self.config.pos_lower,self.config.pos_upper)
        self._step=0;self._start_qpos=self.qpos.clone()
        current=self.ee_pose_at_base
        self._target_pose=Pose.create_from_pq(current.p+action,current.q)
        kin=self.kinematics
        q=self.articulation.get_qpos()[:,kin.active_ancestor_joint_idxs]
        J=kin.pk_chain.jacobian(q)[:,:,kin.qmask]
        tip=(self.articulation.pose.inv()*self.ee_link.pose).p
        offset=current.p-tip
        Jpos=J[:,:3]+torch.cross(J[:,3:].transpose(1,2),offset[:,None,:].expand(-1,J.shape[-1],-1),dim=-1).transpose(1,2)
        delta,_=kin._solve_damped_least_squares(Jpos,action,1e-5)
        self.set_drive_targets(self.qpos+delta)


@dataclass
class SO101PositionControllerConfig(PDEEPosControllerConfig):
    controller_cls=SO101PositionController


@dataclass
class SO101TeleopEEControllerConfig(PDEEPoseControllerConfig):
    controller_cls = SO101TeleopEEController


class _FingerMidpointTCP:
    """Live pose facade, NOT a rigid link: opening the gripper moves the midpoint."""

    def __init__(self, agent):
        self.agent = agent

    @property
    def pose(self):
        return self.agent.tcp_pose


@register_agent()
class SO101OpenR2S(BaseAgent):
    uid = 'so101_openr2s'
    urdf_path = str(Path(__file__).resolve().parents[4] / 'assets/robots/so101/so101.urdf')
    arm_joint_names = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
    gripper_joint_names = ['gripper']
    joint_names = arm_joint_names + gripper_joint_names
    # Common viewer/teleop capability metadata, also used by runtime drive tuning.
    hand_joint_names = gripper_joint_names
    hand_open_qpos = [1.0]
    hand_close_qpos = [-0.174533]
    debug_hand_presets = dict(open=[1.0], close=[-0.174533], full_open=[1.74533])
    initial_qpos = np.array([0, 0, 0, 1.0, -np.pi / 2, 0.6], dtype=np.float32)
    keyframes = dict(ready=Keyframe(qpos=initial_qpos, pose=sapien.Pose()))
    urdf_config = dict(
        _materials=dict(gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)),
        link={name: dict(material='gripper', patch_radius=0.1, min_patch_radius=0.1)
              for name in ('gripper_link', 'moving_jaw_so101_v1_link', 'finger1_tip', 'finger2_tip')},
    )

    @property
    def _controller_configs(self):
        configs = dict(pd_joint_pos=SO101JointPositionControllerConfig(
            joint_names=self.joint_names, lower=None, upper=None,
            stiffness=1000, damping=100, force_limit=100, normalize_action=False,
        ))
        configs['pd_ee_delta_pose'] = dict(
            arm=SO101TeleopEEControllerConfig(
                joint_names=self.arm_joint_names, ee_link='finger1_tip',
                urdf_path=self.urdf_path, pos_lower=-.03, pos_upper=.03,
                rot_lower=-.15, rot_upper=.15, stiffness=1000, damping=100,
                force_limit=100, use_delta=True, use_target=False,
                normalize_action=False, frame='root_translation:root_aligned_body_rotation',
            ),
            gripper=RCPresetHandControllerConfig(
                joint_names=self.gripper_joint_names, open_qpos=self.hand_open_qpos,
                close_qpos=self.hand_close_qpos, stiffness=100, damping=10,
                force_limit=.5, normalize_action=False,
            ),
        )
        configs['pd_ee_delta_pos'] = dict(
            arm=SO101PositionControllerConfig(
                joint_names=self.arm_joint_names,ee_link='finger1_tip',urdf_path=self.urdf_path,
                pos_lower=-.03,pos_upper=.03,stiffness=1000,damping=100,force_limit=100,
                use_delta=True,use_target=False,normalize_action=False,frame='root_translation'),
            gripper=RCPresetHandControllerConfig(
                joint_names=self.gripper_joint_names,open_qpos=self.hand_open_qpos,
                close_qpos=self.hand_close_qpos,stiffness=100,damping=10,force_limit=.5,normalize_action=False))
        return configs

    def _after_loading_articulation(self):
        super()._after_loading_articulation()
        actual = [joint.name for joint in self.robot.active_joints]
        if actual != self.joint_names:
            raise RuntimeError(f'SO-101 joint order mismatch: {actual}')
        self.finger1_link = self.robot.links_map['gripper_link']
        self.finger2_link = self.robot.links_map['moving_jaw_so101_v1_link']
        self.finger1_tip = self.robot.links_map['finger1_tip']
        self.finger2_tip = self.robot.links_map['finger2_tip']
        self.tcp = _FingerMidpointTCP(self)

    @property
    def tcp_pose(self):
        midpoint = (self.finger1_tip.pose.p + self.finger2_tip.pose.p) / 2
        return Pose.create_from_pq(midpoint, self.finger1_link.pose.q)

    @property
    def _sensor_configs(self):
        # Local ROS/SAPIEN frame; override via sensor_configs.wrist_camera.pose.
        # Original Stage 1 pose restored at user request; mount remains provisional.
        # See reports/02a_so101_geometry_camera_qualification.md for geometry evidence.
        return [CameraConfig(
            uid='wrist_camera', pose=sapien_utils.look_at(
                eye=[0, -0.06, -0.04], target=[0, 0, -0.18], up=[0, -1, 0]),
            width=256, height=256, fov=np.pi / 2, near=0.005, far=3,
            mount=self.finger1_link,
        )]

    def is_grasping(self, object, min_force=0.5, max_angle=110):
        """Squint contact heuristic; not a qualified pick-and-place success test."""
        left = self.scene.get_pairwise_contact_forces(self.finger1_link, object)
        right = self.scene.get_pairwise_contact_forces(self.finger2_link, object)
        ld = self.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        rd = -self.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        flags = []
        for force, direction in ((left, ld), (right, rd)):
            angle = torch.rad2deg(common.compute_angle_between(direction, force))
            flags.append((torch.linalg.norm(force, dim=-1) >= min_force) & (angle <= max_angle))
        return flags[0] & flags[1]

    def is_static(self, threshold=0.15):
        return torch.max(torch.abs(self.robot.get_qvel()[:, :5]), dim=1).values <= threshold
