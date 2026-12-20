"""CPU state facade; construction, IK, RRT and acceptance use frozen SlotPlanner.

No gym.make, SAPIEN scene, PhysX scene, rendering or robot dynamics here.
Only qpos/object_relative are supplied from the current GPU slot snapshot.
"""
from types import SimpleNamespace
import hashlib
import numpy as np
import sapien
from ..planner import SlotPlanner
from ..config import TaskGeometry

class SnapshotPlanner(SlotPlanner):
    def __init__(self,spec):
        self.snapshot_qpos=np.zeros(6,dtype=np.float32)
        self.snapshot_relative=sapien.Pose()
        robot=SimpleNamespace(links=[SimpleNamespace(name=n) for n in spec['link_names']],
            active_joints=[SimpleNamespace(name=n) for n in spec['joint_names']],
            pose=[SimpleNamespace(sp=sapien.Pose(spec['base_pose'][:3],spec['base_pose'][3:]))])
        base=SimpleNamespace(agent=SimpleNamespace(robot=robot),task_geometry=TaskGeometry(**spec['geometry']),
            control_mode='pd_joint_pos',control_timestep=spec['control_timestep'])
        env=SimpleNamespace(unwrapped=base)
        super().__init__(env,0,spec['urdf'])
    def setup_planner(self):
        pl=super().setup_planner();original=pl.update_point_cloud
        def traced(points,radius):
            self.cloud_evidence={'sha256':hashlib.sha256(np.asarray(points).tobytes()).hexdigest(),'shape':list(points.shape),'dtype':str(points.dtype),'radius':radius}
            return original(points,radius)
        pl.update_point_cloud=traced
        return pl
    def qpos(self):return getattr(self,'_planning_qpos',self.snapshot_qpos).copy()
    def object_relative(self):return getattr(self,'_planning_relative',self.snapshot_relative)
    def load(self,request):
        self.slot=request['slot'];self.snapshot_qpos=np.array(request['qpos'],dtype=np.float32)
        rel=request['object_relative'];self.snapshot_relative=sapien.Pose(rel[:3],rel[3:])
    def inspect(self):
        pl=self.planner;pl.robot.set_qpos(self.qpos(),True);pl.pinocchio_model.compute_forward_kinematics(self.qpos())
        return {'base_pose':np.r_[self.base_pose.p,self.base_pose.q].tolist(),'qpos':self.qpos().tolist(),
            'body_tcp':np.r_[self.body_tcp.p,self.body_tcp.q].tolist(),'cloud':self.cloud_evidence,
            'normal_objects':list(pl.planning_world.get_normal_object_names()),
            'collision_links':list(pl.robot.get_fcl_model().get_collision_link_names()),
            'joint_limits':np.asarray(pl.joint_limits).tolist(),'joint_vel_limits':pl.joint_vel_limits.tolist(),
            'joint_acc_limits':pl.joint_acc_limits.tolist(),'fk_move_group':pl.pinocchio_model.get_link_pose(pl.move_group_link_id).tolist(),
            'attachment':None if self.attached_relative is None else np.r_[self.attached_relative.p,self.attached_relative.q].tolist()}
