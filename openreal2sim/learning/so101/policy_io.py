"""Official SmolVLA loading/pre/postprocessing shared by checks and inference."""
import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from .bridge_protocol import INPUT_KEYS


def load_policy(path):
    policy=SmolVLAPolicy.from_pretrained(path).to('cuda').eval()
    pre,post=make_pre_post_processors(policy.config,pretrained_path=path,
        preprocessor_overrides={'device_processor':{'device':'cuda'}})
    return policy,pre,post


def tensor_observation(observation):
    if set(observation)!=INPUT_KEYS:raise ValueError('Unexpected policy input (possible diagnostic leakage)')
    result={}
    for key,value in observation.items():
        if key.startswith('observation.images.'):
            # Match LeRobot default_collate's contiguous NCHW layout. Keeping
            # channels-last preserves RGB but changes BF16 vision features.
            result[key]=torch.from_numpy(value).permute(0,3,1,2).contiguous().float()/255
        elif key=='observation.state':result[key]=torch.from_numpy(value).float()
        else:result[key]=value
    return result
