"""Local Unix connection payloads, portable between NumPy 1.x and 2.x."""
from multiprocessing.connection import Client
import numpy as np

AUTHKEY = b'so101-local-simulation-only'
INPUT_KEYS = {'observation.images.front','observation.images.wrist','observation.state','task'}


def unpack_observation(message):
    n=message['num_envs']
    shapes=message.get('camera_shapes', {'front':[256,256,3], 'wrist':[256,256,3]})
    return {'observation.images.front':np.frombuffer(message['front'],dtype=np.uint8).reshape(n,*shapes['front']).copy(),
            'observation.images.wrist':np.frombuffer(message['wrist'],dtype=np.uint8).reshape(n,*shapes['wrist']).copy(),
            'observation.state':np.frombuffer(message['state'],dtype=np.float32).reshape(n,6).copy(),
            'task':message['task']}


class SimulationClient:
    def __init__(self,path):
        self.connection=Client(str(path),family='AF_UNIX',authkey=AUTHKEY)
    def request(self,command,**kwargs):
        self.connection.send(dict(command=command,**kwargs))
        result=self.connection.recv()
        if result.get('error'):raise RuntimeError(result['error'])
        return result
    def close(self):
        self.request('close');self.connection.close()
