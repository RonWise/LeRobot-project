"""Independent, vectorized history gate. No expert stage or privileged action queue."""
import torch


def inside_plate(corners_xy, centers, rotations, half):
    """Require every cube corner to lie 2 mm inside its own plate in plate coordinates."""
    local = (corners_xy - centers[..., None, :]) @ rotations
    return (local.abs() < corners_xy.new_tensor(half) - .002).all(dim=(1, 2))


class PickPlaceHistory:
    def __init__(self,n,device,dwell=20,table_z=0.,support_height=.004,*,relaxed=False):
        self.relaxed=relaxed
        self.n,self.device,self.dwell=n,device,dwell
        self.table_z=table_z;self.support_height=support_height
        for name in ['lifted','transported','released','failed','success']:
            setattr(self,name,torch.zeros(n,dtype=torch.bool,device=device))
        for name in ['lift_ticks','lost_ticks','stable','reason']:
            setattr(self,name,torch.zeros(n,dtype=torch.long,device=device))
        self.last=torch.full((n,),-1,dtype=torch.long,device=device)
    def reset(self,idx):
        for key,value in vars(self).items():
            if isinstance(value,torch.Tensor):value[idx]=-1 if key=='last' else 0
    def update(self,step,m):
        fresh=(step!=self.last)&~self.failed&~self.success
        lifted_now=(m['bottom']>self.table_z+.04)&m['grip']
        self.lift_ticks=torch.where(fresh,torch.where(lifted_now,self.lift_ticks+1,0),self.lift_ticks)
        self.lifted|=fresh&(self.lift_ticks>=4)
        self.transported|=fresh&self.lifted&m['grip']&m['transported']
        placed_support=m['inside']&m['supported']&(abs(m['bottom']-self.support_height)<.004)
        controlled_release=m['open']&self.transported&m['inside']&(m['bottom']<self.table_z+.035)
        lost=self.lifted&~m['grip']&~placed_support&~controlled_release
        self.lost_ticks=torch.where(fresh,torch.where(lost,self.lost_ticks+1,0),self.lost_ticks)
        forbidden=fresh&m['forbidden'];dropped=fresh&(self.lost_ticks>=3)
        self.reason=torch.where(forbidden,torch.full_like(self.reason,1),self.reason)
        self.reason=torch.where(dropped&~self.failed&~forbidden,torch.full_like(self.reason,2),self.reason)
        self.failed|=forbidden|dropped
        # Latch an observed opening at the supported destination, independent of
        # expert stages. Later empty-hand closing must not erase a valid release.
        self.released|=fresh&self.transported&placed_support&~m['grip']&m['open']&~self.failed
        release_ok=self.released if 'home' in m else m['open']
        valid=(self.lifted&self.transported&placed_support&~m['grip']&release_ok&m['quiet']&~self.failed)
        if not self.relaxed:
            valid&=m['retreat']
            if 'closed' in m:valid&=m['closed']
            if 'home' in m:valid&=m['home']
        self.stable=torch.where(fresh,torch.where(valid,self.stable+1,0),self.stable)
        self.success|=fresh&(self.stable>=self.dwell)&~self.failed
        self.last=torch.where(fresh,step,self.last)
        return self.success


class PickOnlyHistory(PickPlaceHistory):
    """Independent physical lift-and-hold gate; no task-stage or action labels."""
    def update(self,step,m):
        fresh=(step!=self.last)&~self.failed&~self.success
        lifted_now=(m['bottom']>self.table_z+.04)&m['grip']
        self.lift_ticks=torch.where(fresh,torch.where(lifted_now,self.lift_ticks+1,0),self.lift_ticks)
        self.lifted|=fresh&(self.lift_ticks>=4)
        lost=self.lifted&~m['grip']
        self.lost_ticks=torch.where(fresh,torch.where(lost,self.lost_ticks+1,0),self.lost_ticks)
        forbidden=fresh&m['forbidden'];dropped=fresh&(self.lost_ticks>=3)
        self.reason=torch.where(forbidden,torch.ones_like(self.reason),self.reason)
        self.reason=torch.where(dropped&~forbidden,torch.full_like(self.reason,2),self.reason)
        self.failed|=forbidden|dropped
        valid=lifted_now&m['quiet']&~self.failed
        self.stable=torch.where(fresh,torch.where(valid,self.stable+1,0),self.stable)
        self.success|=fresh&(self.stable>=self.dwell)&~self.failed
        self.last=torch.where(fresh,step,self.last)
        return self.success


class PickMotion:
    """Finite-difference object motion at the physical control rate (20 Hz).

    PhysX instantaneous constraint-solver velocity can be nonzero while the
    grasped body has only micrometre pose jitter. This measures actual pose
    changes; raw solver speeds remain separately recorded in the environment.
    """
    def __init__(self,n,device,dt=.05):
        self.dt=dt
        self.pose=torch.zeros((n,7),device=device)
        self.last=torch.full((n,),-1,device=device,dtype=torch.long)
        self.linear=torch.full((n,),float('inf'),device=device)
        self.angular=self.linear.clone()

    def reset(self,idx):
        self.last[idx]=-1;self.linear[idx]=float('inf');self.angular[idx]=float('inf')

    def update(self,step,pose):
        fresh=step!=self.last
        valid=fresh&(self.last>=0)&(step==self.last+1)
        q=pose[:,3:]/pose[:,3:].norm(dim=1,keepdim=True).clamp_min(1e-12)
        previous=self.pose[:,3:]/self.pose[:,3:].norm(dim=1,keepdim=True).clamp_min(1e-12)
        sign=torch.where((q*previous).sum(1,keepdim=True)<0,-1.,1.)
        linear=(pose[:,:3]-self.pose[:,:3]).norm(dim=1)/self.dt
        angular=4*torch.asin(((q-sign*previous).norm(dim=1)/2).clamp(max=1))/self.dt
        self.linear=torch.where(valid,linear,torch.where(fresh,float('inf'),self.linear))
        self.angular=torch.where(valid,angular,torch.where(fresh,float('inf'),self.angular))
        self.pose=torch.where(fresh[:,None],pose,self.pose)
        self.last=torch.where(fresh,step,self.last)
        return self.linear,self.angular
