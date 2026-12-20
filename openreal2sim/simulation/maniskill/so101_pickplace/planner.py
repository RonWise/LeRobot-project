"""Per-slot adapter of the qualified MIT SO101 solver; MPlib owns IK and RRT."""
import time,copy
from contextlib import contextmanager
import numpy as np
import mplib
import sapien
from transforms3d.euler import euler2quat
from .vendor.so101 import SO101ArmMotionPlanningSolver
from ..planner_core.stage_result import StageResult

class SlotPlanner(SO101ArmMotionPlanningSolver):
    MOVE_GROUP='gripper_link';OPEN=.6;CLOSED=-.15
    def __init__(self,env,slot,urdf):
        self.slot=slot;self.planning_urdf=str(urdf);self.last_result=None
        super().__init__(env,base_pose=env.unwrapped.agent.robot.pose[slot].sp,vis=False,
                         print_env_info=False,joint_vel_limits=.5,joint_acc_limits=.5)
        g=self.base_env.task_geometry;self.geometry=g
        from mplib.pymp.collision_detection import fcl
        self.fcl=fcl;self.attached_relative=None
        if g.kind=='plate':
            self.build_plate_world()
        else:
            # Candidate-search table has a base footprint exclusion. Every returned
            # segment is independently checked against a FULL table below.
            for i,(size,p) in enumerate([([.36,.7,.05],[.27,0,-.025]),([.36,.7,.05],[-.27,0,-.025]),
                                       ([.18,.285,.05],[0,.2075,-.025]),([.18,.285,.05],[0,-.2075,-.025])]):
                self.planner.planning_world.set_normal_object(f'table_{i}',fcl.CollisionObject(fcl.Box(size),p))
            for i,(p,h) in enumerate(g.boxes):
                self.planner.planning_world.set_normal_object(f'tray_{i}',fcl.CollisionObject(fcl.Box(np.array(h)*2),np.array(p)+[g.tray_x,g.tray_y,0]))
            # MPlib 0.1.1 only tests attached tools against point clouds (verified C++).
            # Deterministic 3mm surface sampling with a 3mm voxel radius is conservative.
            axis_x=np.arange(-.45,.451,.003);axis_y=np.arange(-.35,.351,.003)
            xx,yy=np.meshgrid(axis_x,axis_y);table=np.column_stack([xx.ravel(),yy.ravel(),np.zeros(xx.size)])
            points=[table[(abs(table[:,0])>.095)|(abs(table[:,1])>.070)]]
            for center,half in g.boxes:
                for axis in range(3):
                    other=[i for i in range(3) if i!=axis]
                    u,v=np.meshgrid(*[np.linspace(-half[j],half[j],max(2,int(np.ceil(2*half[j]/.003))+1)) for j in other])
                    for sign in [-1,1]:
                        face=np.zeros((u.size,3));face[:,axis]=sign*half[axis];face[:,other[0]]=u.ravel();face[:,other[1]]=v.ravel()
                        points.append(face+center+[g.tray_x,g.tray_y,0])
            self.planner.update_point_cloud(np.vstack(points),radius=.003)
        moving=sapien.Pose([.0202,.0188,-.0234],euler2quat(np.pi/2,0,0))*sapien.Pose(q=euler2quat(0,0,.3))*sapien.Pose([-.01,-.077,.02])
        self.body_tcp=sapien.Pose((np.array([-.002,0,-.092])+moving.p)/2)
    def build_plate_world(self):
        """Conservative table AABB and exact rotated plate; full table acceptance.

        The AABB contains the complete flattened collision slab. Candidate search
        excludes the base footprint; validation restores the whole slab.
        """
        g=self.geometry;fcl=self.fcl;world=self.planner.planning_world
        x0,y0,x1,y1=g.table_bounds;bx,by=self.base_pose.p[:2]
        # A square exclusion contains the rotated physical base. No exclusion in validate().
        hx=hy=.095
        boxes=[(x0,y0,min(x1,bx-hx),y1),(max(x0,bx+hx),y0,x1,y1),
               (max(x0,bx-hx),y0,min(x1,bx+hx),min(y1,by-hy)),
               (max(x0,bx-hx),max(y0,by+hy),min(x1,bx+hx),y1)]
        points=[]
        for i,(l,b,r,t) in enumerate(boxes):
            if r<=l or t<=b:continue
            world.set_normal_object(f'table_{i}',fcl.CollisionObject(fcl.Box(r-l,t-b,g.table_depth),[(l+r)/2,(b+t)/2,g.table_z-g.table_depth/2]))
            xx,yy=np.meshgrid(np.arange(l,r+.001,.003),np.arange(b,t+.001,.003))
            points.append(np.column_stack([xx.ravel(),yy.ravel(),np.full(xx.size,g.table_z)]))
        q=euler2quat(0,0,g.target_yaw);R=sapien.Pose(q=q).to_transformation_matrix()[:3,:3]
        for i,(center,half) in enumerate(g.boxes):
            p=R@np.asarray(center)+[g.tray_x,g.tray_y,g.table_z]
            world.set_normal_object(f'plate_{i}',fcl.CollisionObject(fcl.Box(np.array(half)*2),p,q))
            for axis in range(3):
                other=[j for j in range(3) if j!=axis]
                u,v=np.meshgrid(*[np.linspace(-half[j],half[j],max(2,int(np.ceil(2*half[j]/.003))+1)) for j in other])
                for sign in [-1,1]:
                    face=np.zeros((u.size,3));face[:,axis]=sign*half[axis];face[:,other[0]]=u.ravel();face[:,other[1]]=v.ravel()
                    points.append(face@R.T+p)
        self.planner.update_point_cloud(np.vstack(points),radius=.003)

    def select_transport(self,target,gripper):
        """Free placement yaw; keep the cube upright at the transport endpoint."""
        started=time.perf_counter();point=(target*self.object_relative()).p
        valid=[];rows=[];last=None
        for degrees in self.geometry.transport_yaw_candidates_deg:
            rotation=sapien.Pose(q=euler2quat(0,0,np.deg2rad(degrees)))*sapien.Pose(q=target.q)
            pose=sapien.Pose(point-rotation.to_transformation_matrix()[:3,:3]@self.object_relative().p,rotation.q)
            path,result=self.plan(pose,'TRANSPORT',gripper,True,transport_search=False)
            row=dict(yaw_offset_deg=float(degrees),success=result.success,status=result.planner_status)
            rows.append(row);last=result
            if path is not None:
                score=float(np.linalg.norm(path[-1,:5]-self.qpos()[:5]))
                row['score']=score;valid.append((score,path,result,degrees))
        if valid:
            _,path,result,degrees=min(valid,key=lambda v:v[0])
        else:path=None;result=last;degrees=None
        result.controller_diag['transport_selection']=dict(selected_yaw_offset_deg=degrees,candidates=rows)
        result.controller_diag['planning_s']=time.perf_counter()-started
        self.last_result=result
        return path,result

    def orientation_limit(self,stage):
        return self.geometry.carry_orientation_limit_deg if stage in ['LIFT','TRANSPORT','RETREAT_UP'] else 2.

    @contextmanager
    def predicted_state(self,qpos,relative):
        missing=object();old_q=getattr(self,'_planning_qpos',missing);old_r=getattr(self,'_planning_relative',missing)
        self._planning_qpos=np.asarray(qpos).copy();self._planning_relative=relative
        try:yield
        finally:
            if old_q is missing:del self._planning_qpos
            else:self._planning_qpos=old_q
            if old_r is missing:del self._planning_relative
            else:self._planning_relative=old_r

    def select_grasp(self,target,gripper,attached=False,yaws=()):
        from .grasp_search import select
        return select(self,target,gripper,yaws)

    def grasp_candidate(self,target,gripper,yaw):
        """Look ahead using an ideal static grasp; still replan after contact."""
        started=time.perf_counter();g=self.geometry
        initial_q=self.qpos();cube=self.world_link_pose(initial_q)*self.object_relative()
        path,result=self.plan(target,'PREGRASP',gripper,False)
        if path is None:return path,result
        original_result=copy.deepcopy(result);lookahead=[];q=path[-1].copy();q[5]=.6
        source=(target*self.body_tcp).p-[0,0,g.pregrasp_height_m]
        relative=self.object_relative()
        delta=np.arctan2(g.release_y-self.base_pose.p[1],g.release_x-self.base_pose.p[0])-np.arctan2(source[1]-self.base_pose.p[1],source[0]-self.base_pose.p[0])
        for stage in g.grasp_lookahead_stages:
            with self.predicted_state(q,relative):
                if stage=='DESCEND':goal=self.tcp_target(source,yaw)
                elif stage=='LIFT':goal=self.tcp_target(source+[0,0,g.lift_height_m],yaw)
                elif stage=='TRANSPORT':goal=self.carried_target([g.release_x,g.release_y,source[2]+g.lift_height_m],yaw+delta)
                elif stage=='PLACE_DESCEND':goal=self.carried_target([g.release_x,g.release_y,g.table_z+g.floor+g.cube_half+.006],yaw+delta)
                else:
                    current=self.world_link_pose(q);goal=sapien.Pose(current.p+[0,0,g.retreat_lift_m],current.q)
                predicted,check=self.plan(goal,stage,.6,stage not in ('DESCEND','RETREAT_UP'))
            lookahead.append(dict(stage=stage,success=check.success,status=check.planner_status,
                validation_samples=check.controller_diag.get('validation_samples',0),
                collisions=check.controller_diag.get('collisions'),cartesian_validation=check.controller_diag.get('cartesian_validation')))
            if predicted is None:
                original_result.success=False;original_result.execution_status='rejected'
                original_result.planner_status='GraspLookaheadFailed:'+stage
                path=None;break
            q=predicted[-1].copy()
            if stage=='DESCEND':relative=self.world_link_pose(q).inv()*cube
        original_result.controller_diag['grasp_candidate']=dict(yaw_rad=yaw,lookahead=lookahead,
            assumption='static cube and open-jaw clearance; physical CLOSE and all later stages are replanned')
        original_result.controller_diag['planning_s']=time.perf_counter()-started
        self.last_result=original_result
        return path,original_result

    def setup_planner(self):
        pl=mplib.Planner(urdf=self.planning_urdf,srdf=self.planning_urdf.replace('.urdf','.srdf'),
             user_link_names=[l.name for l in self.robot.links],user_joint_names=[j.name for j in self.robot.active_joints],move_group=self.MOVE_GROUP)
        pl.set_base_pose(np.r_[self.base_pose.p,self.base_pose.q]);pl.joint_vel_limits*=self.joint_vel_limits;pl.joint_acc_limits*=self.joint_acc_limits
        return pl
    def _transform_pose_for_planning(self,target):return target
    def qpos(self):
        if hasattr(self,'_planning_qpos'):return self._planning_qpos.copy()
        return self.robot.get_qpos()[self.slot].cpu().numpy().copy()
    def tcp_target(self,xyz,yaw=0.):return sapien.Pose(xyz,euler2quat(0,0,yaw))*self.body_tcp.inv()
    def object_relative(self):
        if hasattr(self,'_planning_relative'):return self._planning_relative
        a=self.env_agent.finger1_link.pose[self.slot].sp;b=self.base_env.cube.pose[self.slot].sp
        return a.inv()*b
    def carried_target(self,xyz,yaw):
        relative=self.object_relative();q=euler2quat(0,0,yaw)
        R=sapien.Pose(q=q).to_transformation_matrix()[:3,:3]
        if self.geometry.kind=='plate' and self.geometry.carry_orientation_limit_deg>2:
            # Preserve nominal yaw, but level the OBJECT, not the gripper body.
            object_R=R@relative.to_transformation_matrix()[:3,:3]
            object_yaw=float(np.arctan2(object_R[1,0],object_R[0,0]))
            return sapien.Pose(xyz,euler2quat(0,0,object_yaw))*relative.inv()
        return sapien.Pose(np.asarray(xyz)-R@relative.p,q)
    def sync_attachment(self,enabled):
        self.planner.robot.set_qpos(self.qpos(),True)
        self.planner.planning_world.set_use_attach(enabled)
        self.planner.planning_world.set_use_point_cloud(enabled)
        if enabled:
            self.attach_cube(self.object_relative())
        else:
            self.attached_relative=None;self.planner.planning_world.remove_attach()
    def attach_cube(self,relative):
        self.attached_relative=relative
        self.planner.update_attached_box([2*self.geometry.cube_half]*3,np.r_[relative.p,relative.q])
    def cube_collisions(self,q,initial_support=False):
        self.planner.robot.set_qpos(q,True)
        self.planner.pinocchio_model.compute_forward_kinematics(q)
        pose=self.planner.pinocchio_model.get_link_pose(self.planner.move_group_link_id)
        world=self.base_pose*sapien.Pose(pose[:3],pose[3:])*self.attached_relative
        cube=self.fcl.CollisionObject(self.fcl.Box(*([2*self.geometry.cube_half]*3)),world.p,world.q)
        bottom=float(world.p[2]-np.abs(world.to_transformation_matrix()[2,:3]).sum()*self.geometry.cube_half)
        request=self.fcl.CollisionRequest();bad=[]
        pw=self.planner.planning_world
        for name,obj in zip(pw.get_normal_object_names(),pw.get_normal_objects()):
            if initial_support and name.startswith('table') and bottom>=self.geometry.table_z-.003:
                continue # Intended initial cube/table contact, bounded by PhysX rest offsets.
            if self.fcl.collide(cube,obj,request).is_collision():bad.append(['carried_cube',name,'carried_cube',name])
        model=self.planner.robot.get_fcl_model()
        for name,obj in zip(model.get_collision_link_names(),model.get_collision_objects()):
            if name in ['gripper_link','moving_jaw_so101_v1_link']:continue
            if self.fcl.collide(cube,obj,request).is_collision():bad.append(['carried_cube','robot','carried_cube',name])
        return bad
    def validate(self,positions,gripper,attached=False,initial_support=False):
        """No table hole in execution acceptance; only base_link/table is allowed."""
        world=self.planner.planning_world
        g=self.geometry;x0,y0,x1,y1=g.table_bounds
        world.set_normal_object('table_full',self.fcl.CollisionObject(
            self.fcl.Box(x1-x0,y1-y0,g.table_depth),[(x0+x1)/2,(y0+y1)/2,g.table_z-g.table_depth/2]))
        checked=0;bad=[]
        try:
            full=np.column_stack([np.asarray(positions)[:,:5],np.full(len(positions),gripper)])
            for i in range(len(full)):
                start=full[max(0,i-1)];end=full[i]
                count=max(1,int(np.ceil(np.max(abs(end-start))/.01)))
                for q in np.linspace(start,end,count+1):
                    checked+=1
                    contacts=self.planner.check_for_env_collision(qpos=q,use_attach=attached)
                    contacts+=self.planner.check_for_self_collision(qpos=q)
                    for c in contacts:
                        names={c.link_name1,c.link_name2}
                        if 'base_link' in names and 'table_full' in names:continue
                        bad.append([c.object_name1,c.object_name2,c.link_name1,c.link_name2])
                    if attached:
                        if self.attached_relative is None:raise RuntimeError('Missing measured object attachment')
                        bad.extend(self.cube_collisions(q,initial_support))
                    if bad:return checked,bad
        finally:world.remove_normal_object('table_full')
        return checked,bad
    def plate_goal_qpos(self,target,attached,current_qpos=None,joint_margin=1e-6,require_grasp_attitude=True,orientation_limit_deg=2.,upright_object=False,axis_limit_deg=2.):
        """Five-DOF grasp IK: position + horizontal jaw-closing axis.

        Approach tilt is free (bounded to 45 degrees from down). Fixing a full
        six-DOF top-down pose overconstrains the SO101 away from the old workspace.
        MPlib still plans and every interpolated segment still passes validate().
        """
        if orientation_limit_deg>2:
            from .adaptive_ik import solve
            return solve(self,target,attached,self.qpos() if current_qpos is None else current_qpos,joint_margin,orientation_limit_deg,upright_object=upright_object)
        from scipy.optimize import least_squares
        g=self.geometry;pl=self.planner
        offset=self.object_relative().p if attached else self.body_tcp.p
        T=target.to_transformation_matrix();point=T[:3,3]+T[:3,:3]@offset
        axis=T[:3,0];base=self.base_pose
        limits=np.asarray(pl.joint_limits)[:5]
        current=self.qpos() if current_qpos is None else np.asarray(current_qpos);gripper=current[5]
        def fk(x):
            q=np.r_[x,gripper];pl.pinocchio_model.compute_forward_kinematics(q)
            v=pl.pinocchio_model.get_link_pose(pl.move_group_link_id)
            return base*sapien.Pose(v[:3],v[3:])
        def residual(x):
            pose=fk(x);matrix=pose.to_transformation_matrix()
            return np.r_[matrix[:3,3]+matrix[:3,:3]@offset-point,axis_weight*(matrix[:3,0]-axis)]
        seeds=[current[:5],np.zeros(5)]
        if g.ik_seed_qpos:seeds.insert(1,np.asarray(g.ik_seed_qpos)[:5])
        # Prefer the historical solution, then search with residuals scaled by
        # the SAME acceptance tolerances. The old 0.1 m/rad objective can reject
        # an attainable 1 mm / 2 deg pose by over-prioritizing orientation.
        position_tolerance=.001
        axis_tolerance=2*np.sin(np.deg2rad(axis_limit_deg)/2)
        candidates=[(seed,.1,'preferred') for seed in seeds]
        branch_seed=np.asarray(g.ik_seed_qpos)[:5] if g.ik_seed_qpos else np.zeros(5)
        alternative_seeds=[np.asarray(seed).copy() for seed in seeds]
        for fraction in (.1,.9):
            seed=branch_seed.copy()
            seed[4]=limits[4,0]+fraction*(limits[4,1]-limits[4,0])
            alternative_seeds.append(seed)
        candidates.extend((seed,position_tolerance/axis_tolerance,'tolerance_scaled') for seed in alternative_seeds)
        diagnostics=[]
        for seed,axis_weight,search in candidates:
            fit=least_squares(residual,np.clip(seed,limits[:,0]+joint_margin+1e-5,limits[:,1]-joint_margin-1e-5),
                bounds=(limits[:,0]+joint_margin,limits[:,1]-joint_margin),max_nfev=100,ftol=1e-7,xtol=1e-7,gtol=1e-7)
            pose=fk(fit.x);matrix=pose.to_transformation_matrix();r=residual(fit.x)
            position_error=float(np.linalg.norm(r[:3]));axis_error=float(np.linalg.norm(r[3:])/axis_weight)
            down_cos=float(matrix[2,2]) # approach = -local Z; require near world -Z
            q=np.r_[fit.x,gripper]
            # Native planner also checks endpoint; never accept an unchecked endpoint.
            collisions=pl.check_for_env_collision(qpos=q,use_attach=attached)+pl.check_for_self_collision(qpos=q)
            diag=dict(position_error_m=position_error,closing_axis_chord_error=axis_error,down_cos=down_cos,
                search=search,axis_weight_m=axis_weight,seed=np.asarray(seed).tolist(),
                nfev=fit.nfev,endpoint_collisions=len(collisions),qpos=q.tolist(),resolved_goal_pose=np.r_[pose.p,pose.q].tolist())
            diagnostics.append(diag)
            if position_error<position_tolerance and axis_error<axis_tolerance and (not require_grasp_attitude or down_cos>=(0. if self.geometry.grasp_tilt_candidates_deg else np.cos(np.pi/4))) and not collisions:
                return q,diagnostics
        return None,diagnostics

    def world_link_pose(self,qpos):
        self.planner.pinocchio_model.compute_forward_kinematics(qpos)
        pose=self.planner.pinocchio_model.get_link_pose(self.planner.move_group_link_id)
        return self.base_pose*sapien.Pose(pose[:3],pose[3:])

    def vertical_path_metrics(self,positions,gripper,offset,start,target,require_grasp_attitude=True,orientation_limit_deg=2.):
        # Check the interpolated command path, not just its end pose. The same
        # <=0.01 rad subdivision is used by collision acceptance.
        points=[];angle_errors=[];axis_errors=[];down_cos=[]
        full=np.column_stack([np.asarray(positions)[:,:5],np.full(len(positions),gripper)])
        R0=start.to_transformation_matrix()[:3,:3]
        for i,end in enumerate(full):
            previous=full[max(0,i-1)]
            count=max(1,int(np.ceil(np.max(abs(end-previous))/.01)))
            for q in np.linspace(previous,end,count+1):
                pose=self.world_link_pose(q);points.append((pose*offset).p)
                R=pose.to_transformation_matrix()[:3,:3]
                angle_errors.append(float(np.arccos(np.clip((np.trace(R0.T@R)-1)/2,-1,1))))
                axis_errors.append(float(np.arccos(np.clip(R0[:,0]@R[:,0],-1,1))))
                down_cos.append(float(R[2,2]))
        points=np.asarray(points);origin=(start*offset).p;goal=(target*offset).p
        direction=np.sign(goal[2]-origin[2])
        metrics=dict(samples=len(points),max_xy_drift_m=float(np.linalg.norm(points[:,:2]-origin[:2],axis=1).max()),
            max_orientation_error_rad=max(angle_errors),max_closing_axis_error_rad=max(axis_errors),min_down_cos=min(down_cos),end_z_error_m=float(abs(points[-1,2]-goal[2])),
            max_z_backtrack_m=float(max(0.,-np.min(np.diff(points[:,2])*direction))))
        metrics['accepted']=bool(metrics['max_xy_drift_m']<=.002 and metrics['end_z_error_m']<=.001
            and metrics['max_z_backtrack_m']<=.0005 and metrics['max_closing_axis_error_rad']<=np.deg2rad(orientation_limit_deg)+1e-7
            and (orientation_limit_deg<=2 or metrics['max_orientation_error_rad']<=np.deg2rad(orientation_limit_deg)+1e-7) and (metrics['min_down_cos']>=(0. if self.geometry.grasp_tilt_candidates_deg else np.cos(np.pi/4)) if require_grasp_attitude
                 else metrics['max_orientation_error_rad']<=np.deg2rad(2)))
        return metrics

    def vertical_waypoints(self,start,target,offset,qpos,attached,use_cloud,require_grasp_attitude=True,orientation_limit_deg=2.):
        """Existing five-DOF IK selects poses; MPlib computes every path segment.

        Preserve the tracked point's XY and the jaw-closing axis. Tilt is free,
        as in the original plate IK. MPlib TOPP retimes the combined MPlib path
        once, so the robot does not stop at each intermediate IK waypoint.
        RRT segments are accepted only if the entire resulting path stays in
        the same 2mm vertical corridor; a free-space detour cannot pass.
        """
        origin=(start*offset).p;destination=(target*offset).p
        count=max(2,int(np.ceil(abs(destination[2]-origin[2])/.004)))
        current=np.asarray(qpos).copy();path=[current[:5]];ik=[]
        R=start.to_transformation_matrix()[:3,:3]
        for alpha in np.linspace(0,1,count+1)[1:]:
            point=origin+alpha*(destination-origin)
            desired=sapien.Pose(point-R@offset.p,start.q)
            goal,diagnostics=self.plate_goal_qpos(desired,attached,current_qpos=current,joint_margin=.001,require_grasp_attitude=require_grasp_attitude,orientation_limit_deg=orientation_limit_deg)
            ik.append(dict(fraction=float(alpha),solutions=diagnostics))
            if goal is None:return {'status':'Vertical IK Failed'},ik
            segment=self.planner.plan_qpos_to_qpos([goal],current,
                time_step=self.base_env.control_timestep,planning_time=.2,use_attach=attached,use_point_cloud=use_cloud)
            if segment['status']!='Success':return segment,ik
            points=np.asarray(segment['position'])
            if len(points)<2:return {'status':'Empty vertical segment'},ik
            path.extend(points[1:,:5]);current=np.r_[points[-1,:5],current[5]]
        path=np.asarray(path)
        path=path[np.r_[True,np.max(np.abs(np.diff(path,axis=0)),axis=1)>1e-8]]
        times,positions,velocity,acceleration,duration=self.planner.TOPP(path,self.base_env.control_timestep)
        return dict(status='Success',position=positions,time=times,velocity=velocity,acceleration=acceleration,duration=duration),ik

    def plan(self,target,stage,gripper,attached=False,joint_goal=None,grasp_candidate_yaw=None,transport_search=True,grasp_candidate_tilt_deg=None,directional_approach=False):
        if directional_approach:
            if stage!='DESCEND' or attached or not self.geometry.grasp_tilt_candidates_deg:raise ValueError('Invalid directional approach request')
            from .grasp_tilt import approach
            return approach(self,target,gripper)
        if grasp_candidate_tilt_deg is not None:
            if stage!='PREGRASP' or attached or grasp_candidate_yaw is None or not self.geometry.grasp_tilt_candidates_deg:raise ValueError('Invalid tilt candidate request')
            if not np.isfinite(grasp_candidate_tilt_deg) or not 0<=grasp_candidate_tilt_deg<=90:raise ValueError('Tilt outside 0..90 degrees')
            from .grasp_tilt import candidate
            return candidate(self,target,gripper,grasp_candidate_yaw,grasp_candidate_tilt_deg)
        if grasp_candidate_yaw is not None:
            return self.grasp_candidate(target,gripper,grasp_candidate_yaw)
        if stage=='TRANSPORT' and attached and self.geometry.carry_orientation_limit_deg>2 and transport_search:
            return self.select_transport(target,gripper)
        orientation_limit_deg=self.orientation_limit(stage)
        started=time.perf_counter();self.sync_attachment(attached)
        initial_support=stage=='LIFT'
        use_cloud=attached and not initial_support
        self.planner.planning_world.set_use_point_cloud(use_cloud)
        grasp_ik=[];resolved=None;cartesian_diag=None;start_projection=None;vertical_ik=[];vertical_method='MPlib.plan_screw';approach_relaxed=False
        requested_target=np.r_[target.p,target.q].tolist()
        require_grasp_attitude=stage!='INITIAL_LIFT'
        cartesian=stage in ['INITIAL_LIFT','DESCEND','LIFT','PLACE_DESCEND','RETREAT_UP'] and self.geometry.kind=='plate'
        if joint_goal is not None:
            goal=np.asarray(joint_goal,dtype=float);limits=np.asarray(self.planner.joint_limits)
            if stage!='RETURN_HOME' or attached or goal.shape!=(6,) or not np.isfinite(goal).all() or (goal<limits[:,0]).any() or (goal>limits[:,1]).any():
                raise ValueError('Invalid collision-checked home joint target')
            # After release the cube is an obstacle, no longer an attached tool.
            cube=self.world_link_pose(self.qpos())*self.object_relative()
            self.planner.planning_world.set_normal_object('released_cube',self.fcl.CollisionObject(
                self.fcl.Box(*([2*self.geometry.cube_half]*3)),cube.p,cube.q))
            try:
                result=self.planner.plan_qpos_to_qpos([goal],self.qpos(),time_step=self.base_env.control_timestep,use_attach=False,use_point_cloud=False)
                if result['status']=='Success':
                    # Validate here while the placed cube is still in the world.
                    home_validation=self.validate(result['position'],self.qpos()[5],False,False)
            finally:self.planner.planning_world.remove_normal_object('released_cube')
        elif stage=='DESCEND' and self.geometry.kind=='plate' and self.geometry.approach_orientation_limit_deg>2:
            from .approach import aligned_descent, descent_metrics
            limits=np.asarray(self.planner.joint_limits);measured=self.qpos()
            planning_start=np.clip(measured,limits[:,0]+1e-6,limits[:,1]-1e-6)
            start_projection=float(np.max(np.abs(planning_start-measured)))
            current=self.world_link_pose(planning_start)
            vertical_method='MPlib.RRTConnect_aligned_descent_TOPP'
            if start_projection>.002:result={'status':'StartStateOutOfLimits'}
            else:result,vertical_ik=aligned_descent(self,current,target,planning_start)
            if result['status']=='Success':
                cartesian_diag=descent_metrics(self,result['position'],planning_start[5],current,target)
                if not cartesian_diag['accepted']:result['status']='CartesianValidationFailed'
        elif cartesian:
            # PhysX measured joints can exceed a stop slightly under load.
            # Match MPlib's joint-space start projection; never clip a whole path.
            limits=np.asarray(self.planner.joint_limits)
            measured=self.qpos();planning_start=np.clip(measured,limits[:,0]+1e-6,limits[:,1]-1e-6)
            start_projection=float(np.max(np.abs(planning_start-measured)))
            current=self.world_link_pose(planning_start)
            offset=self.object_relative() if attached else self.body_tcp
            dz=float((target*offset).p[2]-(current*offset).p[2])
            # Translation along world Z, preserving the measured grasp attitude.
            # Any fallback must pass the same vertical-path acceptance checks.
            target=sapien.Pose(current.p+[0,0,dz],current.q)
            if start_projection>.002:
                result={'status':'StartStateOutOfLimits'}
            else:
                result=self.planner.plan_screw(np.r_[target.p,target.q],planning_start,qpos_step=.025,
                    time_step=self.base_env.control_timestep,use_attach=attached,use_point_cloud=use_cloud,wrt_world=True)
            if result['status']=='Success':
                candidate=np.asarray(result['position'])[:,:5]
                if (candidate<limits[:5,0]-1e-6).any() or (candidate>limits[:5,1]+1e-6).any():
                    result['status']='JointLimitValidationFailed'
            if result['status']=='Success':
                cartesian_diag=self.vertical_path_metrics(result['position'],self.qpos()[5],offset,current,target,require_grasp_attitude=require_grasp_attitude,orientation_limit_deg=orientation_limit_deg)
                if not cartesian_diag['accepted']:result['status']='CartesianValidationFailed'
            if result['status']!='Success' and start_projection<=.002:
                vertical_method='MPlib.RRTConnect_vertical_waypoints_TOPP'
                result,vertical_ik=self.vertical_waypoints(current,target,offset,planning_start,attached,use_cloud,require_grasp_attitude=require_grasp_attitude,orientation_limit_deg=orientation_limit_deg)
                if result['status']=='Success':
                    cartesian_diag=self.vertical_path_metrics(result['position'],self.qpos()[5],offset,current,target,require_grasp_attitude=require_grasp_attitude,orientation_limit_deg=orientation_limit_deg)
                    if not cartesian_diag['accepted']:result['status']='CartesianValidationFailed'
        elif self.geometry.kind=='plate':
            goal,grasp_ik=self.plate_goal_qpos(target,attached,orientation_limit_deg=orientation_limit_deg,upright_object=stage=='TRANSPORT' and attached)
            if goal is None and stage=='PREGRASP' and self.geometry.approach_orientation_limit_deg>2:
                goal,relaxed_ik=self.plate_goal_qpos(target,False,axis_limit_deg=self.geometry.approach_orientation_limit_deg)
                grasp_ik.extend(relaxed_ik);approach_relaxed=goal is not None
            result={'status':'IK Failed! No valid position/closing-axis solution.'} if goal is None else self.planner.plan_qpos_to_qpos(
                [goal],self.qpos(),time_step=self.base_env.control_timestep,use_attach=attached,use_point_cloud=use_cloud)
        else:
            result=self.planner.plan_qpos_to_pose(np.r_[target.p,target.q],self.qpos(),
                  time_step=self.base_env.control_timestep,use_attach=attached,use_point_cloud=use_cloud,wrt_world=True)
        raw=result['status'];validations=0;collisions=[]
        if raw=='Success':
            full=np.column_stack([np.asarray(result['position'])[:,:5],np.full(len(result['position']),gripper)])
            limits=np.asarray(self.planner.joint_limits)
            if not np.isfinite(full).all() or (full<limits[:,0]-1e-6).any() or (full>limits[:,1]+1e-6).any():
                raw='JointLimitValidationFailed'
            else:
                validations,collisions=home_validation if joint_goal is not None else self.validate(result['position'],self.qpos()[5],attached,initial_support)
                pose=self.world_link_pose(full[-1]);resolved=np.r_[pose.p,pose.q].tolist()
        ok=raw=='Success' and not collisions
        self.last_result=StageResult(stage_name=stage,success=ok,planner_status=raw,
                execution_status='queued' if ok else 'rejected',
                controller_diag=dict(slot=self.slot,planning_s=time.perf_counter()-started,
                    orientation_limit_deg=orientation_limit_deg,
                    joint_goal=None if joint_goal is None else np.asarray(joint_goal).tolist(),
                    planning_method=vertical_method if cartesian else 'MPlib.RRTConnect',vertical_ik=vertical_ik,
                    cartesian_segment=cartesian,cartesian_validation=cartesian_diag,start_projection_rad=start_projection,
                    grasp_ik=grasp_ik,approach_relaxed=approach_relaxed,resolved_goal_pose=resolved,attached_cube=attached,attached_fcl_validation=attached,
                    released_cube_obstacle=joint_goal is not None,point_cloud=use_cloud,initial_support_pair=initial_support,
                    validation_samples=validations,collisions=collisions,current_qpos=self.qpos().tolist(),
                    requested_target_pose=requested_target,target_pose=np.r_[target.p,target.q].tolist()))
        if not ok:return None,self.last_result
        positions=np.asarray(result['position'])[:,:5]
        positions=np.vstack([positions,np.repeat(positions[-1:,:],6,axis=0)])
        return np.column_stack([positions,np.full(len(positions),gripper)]).astype('float32'),self.last_result
