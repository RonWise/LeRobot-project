"""Bounded data loading and deterministic diagnostics; never changes the BC objective."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from .evidence import digest, preserved_rng


def loader_options(config):
    workers=config.get('num_workers',0)
    prefetch=config.get('prefetch_factor',1)
    persistent=config.get('persistent_workers',workers>0)
    if not isinstance(workers,int) or workers<0:raise ValueError('num_workers must be nonnegative')
    if not isinstance(prefetch,int) or prefetch<1:raise ValueError('prefetch_factor must be positive')
    if not isinstance(persistent,bool) or (not workers and persistent):
        raise ValueError('persistent_workers requires positive num_workers')
    return {'prefetch_factor':prefetch if workers else None,'persistent_workers':persistent}


class _Proxy:
    def __init__(self,original,**overrides):self.original=original;self.overrides=overrides
    def __getattr__(self,key):return self.overrides[key] if key in self.overrides else getattr(self.original,key)


def trainer_torch(torch_module,config,*,replay_sampling=None,sampler_state=None,on_loader=None):
    """Only the trainer's torch name is replaced; global torch/Accelerate stay untouched."""
    options=loader_options(config)
    def factory(*args,**kwargs):
        kwargs.update(options)
        if replay_sampling is not None:
            from .replay_sampling import loader_kwargs
            if len(args)!=1:
                raise ValueError('Replay loader expects one positional dataset argument')
            kwargs=loader_kwargs(args[0],kwargs,config,replay_sampling)
            if sampler_state is not None:kwargs['batch_sampler'].load_state_dict(sampler_state)
            # Worker initialization must not advance the policy's global RNG.
            kwargs['generator']=torch_module.Generator().manual_seed(config['seed'])
        elif sampler_state is not None:
            raise ValueError('Resume requires the qualified deterministic replay sampler')
        loader=torch_module.utils.data.DataLoader(*args,**kwargs)
        if on_loader is not None:on_loader(loader)
        return loader
    return _Proxy(torch_module,utils=_Proxy(torch_module.utils,
                  data=_Proxy(torch_module.utils.data,DataLoader=factory)))


def select_probes(candidates,limit,seed):
    """Round-robin stages, then least represented episode; independent of input order."""
    if limit<1:raise ValueError('Probe budget must be positive')
    candidates=sorted(candidates,key=lambda r:(r['episode_index'],r['frame_index'],r['stage']))
    keys=[(r['episode_index'],r['frame_index']) for r in candidates]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate probe windows')
    rng=random.Random(seed);rng.shuffle(candidates)
    queues=defaultdict(list)
    for r in candidates:queues[r['stage']].append(r)
    stages=sorted(queues);rng.shuffle(stages);counts=Counter();chosen=[]
    while queues and len(chosen)<limit:
        for stage in stages:
            if stage not in queues:continue
            values=queues[stage]
            index=min(range(len(values)),key=lambda i:counts[values[i]['episode_index']])
            row=values.pop(index);chosen.append(row);counts[row['episode_index']]+=1
            if not values:del queues[stage]
            if len(chosen)==limit:break
    return sorted(chosen,key=lambda r:(r['episode_index'],r['frame_index']))


def load_probe_manifest(path,expected_hash,split):
    if digest(path)!=expected_hash:raise ValueError('Probe manifest hash changed')
    plan=json.loads(Path(path).read_text())
    for name in ('train','validation'):
        rows=plan[name];seen=set()
        if not rows:raise ValueError('Empty probe split: '+name)
        for r in rows:
            key=(r['episode_index'],r['frame_index'])
            if key[0] not in split[name]:raise ValueError('Probe episode outside its split')
            if key[1]<0 or key in seen:raise ValueError('Invalid or duplicate probe frame')
            seen.add(key)
    return plan


def fixed_noise(rows,seed,cfg,model):
    """Same noise/time per episode/frame, independent of validation batch boundaries."""
    import torch
    noises=[];times=[]
    with preserved_rng():
        for row in rows:
            identity=f"{seed}:{row['episode_index']}:{row['frame_index']}".encode()
            torch.manual_seed(int.from_bytes(hashlib.sha256(identity).digest()[:8],'little')%(2**63-1))
            noises.append(torch.randn((1,cfg.chunk_size,cfg.max_action_dim),device=cfg.device))
            times.append(model.sample_time(1,cfg.device))
    return torch.cat(noises),torch.cat(times)


def exposure_record(total,delta,full):
    result={'episode_frame_exposure_delta':dict(delta),'unique_train_episodes_seen':len(total)}
    if full:result['episode_frame_exposure']=dict(total)
    return result


def detailed_validation_due(config,step,final_step):
    return step in (0,final_step) or step%config.get('action_every_steps',config['every_steps'])==0


class ProbeCache:
    """CPU uint8 RGB cache of a fixed probe set; decode once, exact float RGB restoration."""
    def __init__(self,dataset,indices,workers=2,max_bytes=2*1024**3):
        import torch
        from torch.utils.data import DataLoader,Subset
        self.rows=[];self.bytes=0
        # batch_size=None avoids collation/copy overhead and limits shared-memory queues.
        with preserved_rng():
            loader=DataLoader(Subset(dataset,indices),batch_size=None,num_workers=workers,
                              prefetch_factor=1 if workers else None,
                              generator=torch.Generator().manual_seed(1701))
            for raw in loader:
                saved={}
                for k,v in raw.items():
                    if k.startswith('observation.images.') and not k.endswith('_is_pad'):
                        if v.dtype!=torch.float32:raise ValueError('Expected decoded float32 RGB')
                        value=(v*255).round().to(torch.uint8)
                        if not torch.equal(value.float()/255,v):raise ValueError('RGB cache is not lossless')
                    else:value=v.clone() if isinstance(v,torch.Tensor) else v
                    if isinstance(value,torch.Tensor):self.bytes+=value.numel()*value.element_size()
                    saved[k]=value
                if self.bytes>max_bytes:raise ValueError('Fixed probe cache exceeds configured memory budget')
                self.rows.append(saved)
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        import torch
        return {k:(v.float()/255 if v.dtype==torch.uint8 and k.startswith('observation.images.')
                   else v.clone()) if isinstance(v,torch.Tensor) else v for k,v in self.rows[index].items()}


def resolve_probe_indices(hf_dataset,rows):
    # Column iteration with torch formatting materializes hundreds of thousands
    # of scalar tensors. Bulk numeric formatting respects HF select/filter indices.
    columns=hf_dataset.with_format('numpy',columns=['episode_index','frame_index'])[:]
    lookup={(int(e),int(f)):i for i,(e,f) in enumerate(zip(columns['episode_index'],columns['frame_index']))}
    try:return [lookup[(r['episode_index'],r['frame_index'])] for r in rows]
    except KeyError as exc:raise ValueError('Probe frame outside dataset') from exc
