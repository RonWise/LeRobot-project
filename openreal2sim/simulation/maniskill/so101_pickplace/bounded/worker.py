"""Fresh CPU-only process. Only this process constructs MPlib/FCL instances."""
import argparse,dataclasses,json,os,socket,time,traceback
from pathlib import Path
import numpy as np
import sapien
import torch
from .protocol import send,receive,digest
from .engine import SnapshotPlanner

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fd',type=int,required=True);ap.add_argument('--spec',required=True);ap.add_argument('--generation',type=int,required=True);ap.add_argument('--diagnostic',action='store_true');args=ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    spec=json.loads(Path(args.spec).read_text());planner=SnapshotPlanner(spec)
    sock=socket.socket(fileno=args.fd)
    send(sock,{'kind':'ready','generation':args.generation,'spec_sha256':digest(spec),'pid':os.getpid(),'cuda_initialized':torch.cuda.is_initialized(),'model':planner.inspect()},time.monotonic()+10)
    while True:
        try:r=receive(sock,time.monotonic()+86400)
        except EOFError:return
        ident={k:r[k] for k in ['request_id','generation','context','payload_sha256']}
        try:
            if r['generation']!=args.generation:raise ValueError('wrong worker generation')
            payload=r['payload']
            if digest(payload)!=r['payload_sha256']:raise ValueError('request digest mismatch')
            planner.load(payload);op=payload.get('op','plan');result=None;positions=None;diagnostic=None
            if op=='plan':
                target=payload['target'];positions,result=planner.plan(sapien.Pose(target[:3],target[3:]),payload['stage'],payload['gripper'],payload['attached'],joint_goal=payload.get('joint_goal'),grasp_candidate_yaw=payload.get('grasp_candidate_yaw'),grasp_candidate_tilt_deg=payload.get('grasp_candidate_tilt_deg'),directional_approach=payload.get('directional_approach',False))
            elif op=='check_command':
                from .recovery import validate_command_path
                positions,result=validate_command_path(planner,payload['command'],payload['stage'],payload['attached'])
            elif args.diagnostic:
                if op=='inspect':
                    planner.sync_attachment(payload.get('attached',False));diagnostic=planner.inspect()
                elif op=='collision_probe':
                    # Exact nonreturning FCL query captured in original E4a; no artificial sleep.
                    diagnostic={'collisions':len(planner.planner.check_for_env_collision(qpos=np.array(payload['query_qpos'],dtype=np.float64),use_attach=False))}
                elif op=='validate':
                    planner.sync_attachment(payload.get('attached',False))
                    if 'attachment_override' in payload:
                        rel=payload['attachment_override'];planner.attach_cube(sapien.Pose(rel[:3],rel[3:]))
                    obstacle=payload.get('obstacle')
                    try:
                        if obstacle:planner.planner.planning_world.set_normal_object('regression_obstacle',planner.fcl.CollisionObject(planner.fcl.Box(obstacle['size']),obstacle['position']))
                        n,bad=planner.validate(np.array(payload['positions']),payload['validation_gripper'],payload.get('attached',False),payload.get('initial_support',False));diagnostic={'checked':n,'collisions':bad,'accepted':not bad,'model':planner.inspect()}
                    finally:
                        if obstacle:planner.planner.planning_world.remove_normal_object('regression_obstacle')
                else:raise ValueError('unknown diagnostic operation')
            else:raise ValueError('diagnostic operation disabled for production worker')
            response={**ident,'kind':'result','positions':None if positions is None else positions.tolist(),'stage_result':None if result is None else dataclasses.asdict(result),'diagnostic':diagnostic,'worker_pid':os.getpid(),'cuda_initialized':torch.cuda.is_initialized()}
            assert not response['cuda_initialized']
        except Exception as exc:
            traceback.print_exc();response={**ident,'kind':'error','error':type(exc).__name__+': '+str(exc),'positions':None,'stage_result':None}
        try:send(sock,response,time.monotonic()+10)
        except (BrokenPipeError,EOFError,TimeoutError):return
if __name__=='__main__':main()
