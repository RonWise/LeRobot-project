"""SO101 task on the existing OpenReal2Sim loader and native GPU physics."""
import itertools
import xml.etree.ElementTree as ET
import numpy as np
import torch
import sapien
from transforms3d.euler import euler2quat
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from openreal2sim.simulation.maniskill.envs.openr2s_ms_env import OpenReal2SimEnv
from .config import GEOMETRY,HORIZON,ROOT
from .evaluator import PickPlaceHistory,PickOnlyHistory,PickMotion,inside_plate

@register_env('SO101PickPlace-v0',max_episode_steps=HORIZON)
class SO101PickPlaceEnv(OpenReal2SimEnv):
    def __init__(self,*args,geometry=GEOMETRY,relaxed=False,**kwargs):
        if relaxed and (geometry.task_type!='pick_and_place' or geometry.kind!='plate'):
            raise ValueError('--relaxed requires a plate pick-and-place task')
        self.relaxed=relaxed
        self.task_geometry=geometry
        self.episode_horizon=geometry.episode_horizon
        super().__init__(*args,**kwargs)

    def _load_scene(self,options):
        super()._load_scene(options)
        g=self.task_geometry
        if g.kind=='plate':
            fields=('manip_object_id','target_object_id') if g.target_present else ('manip_object_id',)
            for field in fields:
                selected=getattr(self,field)
                expected=getattr(g,field)
                if selected is None or selected not in self.object_actors:
                    raise ValueError(f'{field}={selected!r} is not loaded in this scene')
                if expected and selected!=expected:
                    raise ValueError(f'{field} disagrees with task geometry; rebuild geometry from this config')
            if self.manip_object_id==self.target_object_id:
                raise ValueError('Manipulation and destination actors must be different')
            self.floor=self.object_actors[self.target_object_id] if g.target_present else self.background_actor
            self.cube=self.object_actors[self.manip_object_id]
            print(f'[Task] manip_object_id={self.manip_object_id}, target_object_id={self.target_object_id}')
            self.task_actors=[self.floor] if g.target_present else []
        else:
            self.task_actors=[]
            for name,boxes in [('tray_floor',g.boxes[:1]),('tray_walls',g.boxes[1:])]:
                b=self.scene.create_actor_builder()
                for p,h in boxes:
                    b.add_box_collision(pose=sapien.Pose(p),half_size=h)
                    b.add_box_visual(pose=sapien.Pose(p),half_size=h,material=sapien.render.RenderMaterial(base_color=[.1,.45,.2,1]))
                b.set_initial_pose(sapien.Pose([g.tray_x,g.tray_y,0]))
                self.task_actors.append(b.build_kinematic(name=name))
            self.floor,self.walls=self.task_actors;self.cube=self.object_actors['1']
        self.contact_query=None
        history=PickOnlyHistory if g.task_type=='pick_up' else PickPlaceHistory
        self.history=history(self.num_envs,self.device,dwell=g.pick_hold_steps if g.task_type=='pick_up' else 20,
                             table_z=g.table_z,support_height=g.table_z+g.floor,relaxed=self.relaxed)
        self.pick_motion=PickMotion(self.num_envs,self.device) if g.task_type=='pick_up' else None
        self.home_qpos=torch.zeros((self.num_envs,5),device=self.device)
        self.start_positions=torch.zeros((self.num_envs,3),device=self.device)
        self.task_terminal=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.substeps_total=torch.zeros(self.num_envs,dtype=torch.int64,device=self.device)
        self.forbidden_seen=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.max_forbidden_force=torch.zeros(self.num_envs,device=self.device)
        self.contact_pairs=[('left_cube',self.agent.finger1_link,self.cube,False),
            ('right_cube',self.agent.finger2_link,self.cube,False),('floor_cube',self.floor,self.cube,False)]
        physical=[l for l in self.agent.robot.links if len(l._objs[0].get_collision_shapes())]
        for link in physical:
            for obj in [self.background_actor,*self.task_actors]:
                if link.name=='base_link' and obj is self.background_actor:continue
                self.contact_pairs.append((link.name+'__'+obj.name,link,obj,True))
            if link.name not in ['gripper_link','moving_jaw_so101_v1_link']:
                self.contact_pairs.append((link.name+'__cube',link,self.cube,True))
        srdf=ET.parse(ROOT/'assets/robots/so101/so101.srdf')
        self.srdf_pairs={frozenset([x.get('link1'),x.get('link2')]) for x in srdf.findall('disable_collisions')}
        for a,b in itertools.combinations(physical,2):
            self.contact_pairs.append((a.name+'__'+b.name,a,b,frozenset([a.name,b.name]) not in self.srdf_pairs))
        self.forbidden_mask=torch.tensor([p[3] for p in self.contact_pairs],device=self.device)
        self.tick_forces=torch.zeros((len(self.contact_pairs),self.num_envs),device=self.device)
        self.episode_forces=self.tick_forces.clone()
    def _initialize_episode(self,env_idx,options):
        super()._initialize_episode(env_idx,options)
        c=self.agent.controller
        c.config.stiffness=[1000]*5+[100];c.config.damping=[100]*5+[10];c.config.force_limit=[100]*5+[.5]
        c.set_drive_property()
        g=self.task_geometry
        specs=options.get('cases',[dict(x=g.spawn_xy[0],y=g.spawn_xy[1],yaw=g.spawn_yaw) for _ in env_idx])
        if len(specs)!=len(env_idx):raise ValueError('One case required per reset slot')
        half_z=g.cube_half_extents[2] if g.cube_half_extents else g.cube_half
        p=torch.tensor([[v['x'],v['y'],g.table_z+half_z+.002] for v in specs],device=self.device,dtype=torch.float32)
        q=torch.tensor(np.stack([euler2quat(0,0,v.get('yaw',0)) for v in specs]),device=self.device,dtype=torch.float32)
        self.cube.set_pose(Pose.create_from_pq(p,q))
        self.start_positions[env_idx]=p
        self.home_qpos[env_idx]=self.agent.robot.get_qpos()[env_idx,:5].clone()
        self.history.reset(env_idx);self.task_terminal[env_idx]=False
        if self.pick_motion is not None:self.pick_motion.reset(env_idx)
        self.substeps_total[env_idx]=0;self.forbidden_seen[env_idx]=False;self.max_forbidden_force[env_idx]=0
        self.tick_forces[:,env_idx]=0;self.episode_forces[:,env_idx]=0
    def _before_control_step(self):
        self.tick_forces.zero_()
        if self.contact_query is None:
            pairs=[(a._bodies[i],b._bodies[i]) for _,a,b,_ in self.contact_pairs for i in range(self.num_envs)]
            self.contact_query=self.scene.px.gpu_create_contact_pair_impulse_query(pairs)
    def _after_simulation_step(self):
        # Query fresh GPU impulses immediately after EVERY PhysX step, not stale poses.
        self.scene.px.gpu_query_contact_pair_impulses(self.contact_query)
        force=self.contact_query.cuda_impulses.torch().view(-1,self.num_envs,3).norm(dim=-1)/self.scene.px.timestep
        self.tick_forces=torch.maximum(self.tick_forces,force)
        self.episode_forces=torch.maximum(self.episode_forces,force)
        maximum=force[self.forbidden_mask].amax(dim=0)
        self.max_forbidden_force=torch.maximum(self.max_forbidden_force,maximum)
        self.forbidden_seen|=maximum>.1
        self.substeps_total+=1
    def evaluate(self):
        g=self.task_geometry
        half=g.cube_half_extents or (g.cube_half,)*3
        offsets=torch.tensor(list(itertools.product(*[(-h,h) for h in half])),
                             device=self.device,dtype=self.cube.pose.p.dtype)
        T=self.cube.pose.to_transformation_matrix()
        corners=torch.einsum('nij,kj->nki',T[:,:3,:3],offsets)+self.cube.pose.p[:,None,:]
        bottom=corners[:,:,2].amin(dim=1)
        if g.kind=='plate':
            if g.target_present and self.target_object_id in self._initial_object_poses_per_env:
                # The same kinematic actors drive rendering, collision contacts and scoring.
                pose = self.floor.pose
                centers = pose.p[:,:2]
                rotation = pose.to_transformation_matrix()[:,:2,:2]
            else:
                centers = corners.new_tensor([g.tray_x,g.tray_y])
                c,s=np.cos(g.target_yaw),np.sin(g.target_yaw)
                rotation=corners.new_tensor([[c,-s],[s,c]])
            inside=inside_plate(corners[:,:,:2],centers,rotation,g.target_half)
        else:
            delta=corners[:,:,:2]-torch.tensor([g.tray_x,g.tray_y],device=self.device)
            inside=(delta.abs()<g.inner_half-.002).all(dim=(1,2))
        grip=(self.tick_forces[:2]>.05).all(dim=0)
        m=dict(bottom=bottom,inside=inside,grip=grip,supported=self.tick_forces[2]>.01,
               quiet=(self.cube.linear_velocity.norm(dim=1)<.015)&(self.cube.angular_velocity.norm(dim=1)<.2),
               open=self.agent.robot.get_qpos()[:,5]>.45,
               retreat=(self.agent.tcp_pose.p-self.cube.pose.p).norm(dim=1)>.07,
               transported=(self.cube.pose.p[:,:2]-self.start_positions[:,:2]).norm(dim=1)>.06,
               forbidden=self.forbidden_seen)
        if g.kind=='plate':
            m['closed']=self.agent.robot.get_qpos()[:,5]<.05
            m['home']=((self.agent.robot.get_qpos()[:,:5]-self.home_qpos).abs().amax(dim=1)<.04)&(self.agent.robot.get_qvel()[:,:5].abs().amax(dim=1)<.10)
        if g.task_type=='pick_up':
            linear,angular=self.pick_motion.update(self.elapsed_steps,self.cube.pose.raw_pose)
            m.update(solver_linear_speed=self.cube.linear_velocity.norm(dim=1),
                     solver_angular_speed=self.cube.angular_velocity.norm(dim=1),
                     pose_linear_speed=linear,pose_angular_speed=angular,
                     quiet=(linear<.015)&(angular<.2))
        self.history.update(self.elapsed_steps,m)
        self.metrics=m
        return dict(success=self.history.success.clone(),fail=self.history.failed.clone(),
                    lifted=self.history.lifted.clone(),retained=(self.history.lifted & m['grip'] if g.task_type=='pick_up' else self.history.transported).clone(),released=self.history.released.clone(),
                    stable_steps=self.history.stable.clone(),failure_code=self.history.reason.clone(),
                    max_forbidden_force=self.max_forbidden_force.clone(),**m)
    def step(self,action):
        if self.task_terminal.any():raise RuntimeError('Reset terminal slots before another batched action')
        obs,reward,term,trunc,info=super().step(action)
        trunc=trunc|(self.elapsed_steps>=self.episode_horizon)
        self.task_terminal|=term|trunc
        return obs,reward,term,trunc,info
