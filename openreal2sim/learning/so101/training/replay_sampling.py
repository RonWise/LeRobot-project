"""Exact old/new window allocation; changes sampling only, never BC labels."""
import json
import hashlib
from pathlib import Path
import numpy as np
from .evidence import digest


def preserve_window_metadata(batch, raw):
    """Keep the sampled window start across LeRobot's transition conversion.

    The pinned converter drops frame_index while retaining episode_index/index.
    DAgger's focus check needs the original start, not a value reconstructed from
    timestamps. This is complementary metadata, never a policy observation.
    """
    import torch

    episode = batch.get('episode_index')
    if not isinstance(episode, torch.Tensor) or episode.ndim != 1:
        raise ValueError('Missing or invalid processed episode_index for window metadata')
    for key in ('episode_index', 'index'):
        source, target = raw.get(key), batch.get(key)
        if key == 'index' and source is None and target is None:
            continue
        if (not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor)
                or source.shape != episode.shape or target.shape != source.shape
                or source.dtype != torch.int64 or target.dtype != torch.int64
                or not torch.equal(source.detach().cpu(), target.detach().cpu())):
            raise ValueError(f'Preprocessor changed {key} order or identity')
    frame = raw.get('frame_index')
    if (not isinstance(frame, torch.Tensor) or frame.dtype != torch.int64
            or frame.shape != episode.shape or bool((frame < 0).any())):
        raise ValueError('Missing or invalid raw frame_index for DAgger window check')
    if 'frame_index' in batch:
        existing = batch['frame_index']
        if (not isinstance(existing, torch.Tensor) or existing.dtype != frame.dtype
                or existing.shape != frame.shape
                or not torch.equal(existing.detach().cpu(), frame.detach().cpu())):
            raise ValueError('Preprocessor changed frame_index')
    return dict(batch, frame_index=frame.to(device=episode.device))


def validate_pools(pools, train):
    if set(pools) not in ({'old','new'}, {'old','new','pick_with','pick_without'}, {'old','new','pick_with','pick_without','corrections'}):
        raise ValueError('Replay pools must contain old and new only')
    for name, ids in pools.items():
        if (not ids and name!='old') or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Invalid or duplicate episode IDs in '+name)
    all_ids=[i for ids in pools.values() for i in ids]
    if len(all_ids)!=len(set(all_ids)):
        raise ValueError('Replay pools overlap')
    if set(all_ids)!=set(train):
        raise ValueError('Replay pools must partition TRAIN exactly')
    return pools


def load_pools(spec, train=None):
    correction_fields={'corrections_per_batch','correction_focus_per_batch','correction_windows','correction_windows_sha256'}
    if set(spec)-({'pick_per_batch'}|correction_fields) != {'manifest', 'sha256', 'old_per_batch', 'new_per_batch'}:
        raise ValueError('Unknown replay sampling fields')
    if digest(spec['manifest']) != spec['sha256']:
        raise ValueError('Replay pool hash changed')
    for key in ('old_per_batch','new_per_batch') + (('pick_per_batch',) if 'pick_per_batch' in spec else ()):
        if type(spec[key]) is not int or spec[key] < (0 if key=='old_per_batch' else 1):
            raise ValueError('Replay batch counts must be positive integers')
    pools=json.loads(Path(spec['manifest']).read_text())
    if bool(pools.get('old')) != bool(spec['old_per_batch']):
        raise ValueError('Old replay pool and allocation disagree')
    if ('pick_per_batch' in spec)!=('pick_with' in pools):
        raise ValueError('Pick counts disagree with pool names')
    if 'corrections' in pools:
        if not correction_fields<=set(spec) or not spec.get('pick_per_batch'):raise ValueError('Incomplete correction sampling spec')
        total=spec['corrections_per_batch'];focus=spec['correction_focus_per_batch']
        if type(total) is not int or type(focus) is not int or not 0<focus<total:raise ValueError('Invalid correction allocation')
        if digest(spec['correction_windows'])!=spec['correction_windows_sha256']:raise ValueError('Correction window hash changed')
    elif correction_fields & set(spec):raise ValueError('Correction settings without a pool')
    return validate_pools(pools, train if train is not None else [i for ids in pools.values() for i in ids])


def check_batch(episode_ids, pools, old_count, new_count, pick_count=0, correction_count=0):
    groups={k:set(v) for k,v in pools.items()}
    ids=list(map(int,episode_ids))
    if any(i not in set.union(*groups.values()) for i in ids):
        raise ValueError('Training batch contains episode outside replay pools')
    counts={k:sum(i in v for i in ids) for k,v in groups.items()}
    ok=counts['old']==old_count and counts['new']==new_count
    if pick_count:
        ok=ok and sorted([counts.get('pick_with',0),counts.get('pick_without',0)])==[pick_count//2,(pick_count+1)//2]
    else:
        ok=ok and set(counts)=={'old','new'}
    ok=ok and counts.get('corrections',0)==correction_count
    if not ok:raise ValueError('Incorrect replay mixture: '+str(counts))
    return counts


class _ResumableSampler:
    def _signature(self):
        indices=self.indices if isinstance(self.indices,dict) else dict(enumerate(self.indices))
        h=hashlib.sha256()
        for name,values in indices.items():
            h.update(str(name).encode());h.update(np.asarray(values,dtype='<i8').tobytes())
        counts=(self.counts if hasattr(self,'counts') else
                [self.old_count,self.new_count,self.pick_count])
        if getattr(self,'correction_count',0):counts=list(counts)+[self.correction_count,self.correction_focus_count]
        return dict(kind=type(self).__name__,seed=self.seed,steps=self.steps,
                    counts=counts,indices_sha256=h.hexdigest())

    def state_dict(self, *, completed_batches):
        if type(completed_batches) is not int or completed_batches<0:
            raise ValueError('Invalid committed sampler position')
        return dict(schema_version=1,signature=self._signature(),completed_batches=completed_batches)

    def load_state_dict(self,state):
        if (state.get('schema_version')!=1 or state.get('signature')!=self._signature()
            or type(state.get('completed_batches')) is not int or state['completed_batches']<0):
            raise ValueError('Incompatible sampler state')
        self.start_step=state['completed_batches'];self.iteration=0

    def _position(self):
        start=getattr(self,'start_step',0)
        epoch=start//self.steps+self.iteration
        skip=start%self.steps if self.iteration==0 else 0
        self.iteration+=1
        return epoch,skip

    def __len__(self):
        # The resumed run consumes only the remainder of this loader epoch.
        return self.steps-getattr(self,'start_step',0)%self.steps


class ReplayBatchSampler(_ResumableSampler):
    """Uniform window starts within each source pool; replacement across batches.

    Indices refer to the filtered dataset, not global LeRobot row numbers. Every
    batch has the requested counts. Iteration cycles get deterministic new seeds.
    """
    def __init__(self, episode_ids, pools, old_count, new_count, steps, seed):
        episode_ids=np.asarray(episode_ids, dtype=np.int64)
        validate_pools(pools, np.unique(episode_ids).tolist())
        if type(old_count) is not int or old_count<0 or any(type(x) is not int or x <= 0 for x in (new_count,steps)):
            raise ValueError('Batch counts and steps must be positive integers')
        self.indices=[np.flatnonzero(np.isin(episode_ids,pools[k])) for k in ('old','new')]
        self.counts=[old_count,new_count]
        if any(len(ids)<count for ids,count in zip(self.indices,self.counts)):
            raise ValueError('Insufficient distinct windows for exact replay batch')
        if bool(pools['old']) != bool(old_count):raise ValueError('Old replay allocation disagrees with pool')
        self.steps=steps;self.seed=seed;self.iteration=0
        self.batch_size=old_count+new_count;self.drop_last=True

    def __iter__(self):
        epoch,skip=self._position()
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,epoch]))
        for step in range(self.steps):
            batch=np.concatenate([rng.choice(ids,count,replace=False)
                                  for ids,count in zip(self.indices,self.counts)])
            rng.shuffle(batch)
            if step>=skip:yield batch.tolist()


class MultitaskBatchSampler(_ResumableSampler):
    """Exact P&P/Pick allocation with optional old-data replay (zero disables it).

    Picks frame starts uniformly within each pool. The odd Pick slot alternates
    with/without plate even across repeated iterations of an odd-length loader.
    """
    def __init__(self,episode_ids,pools,old_count,new_count,pick_count,steps,seed,*,correction_count=0,correction_focus_count=0,correction_windows=None,frame_indices=None):
        episode_ids=np.asarray(episode_ids,dtype=np.int64)
        validate_pools(pools,np.unique(episode_ids).tolist())
        if set(pools)-{'corrections'}!={'old','new','pick_with','pick_without'}:
            raise ValueError('Multitask sampling requires all four context pools')
        if type(old_count) is not int or old_count<0 or any(type(x) is not int or x<=0 for x in (new_count,pick_count,steps)) or pick_count<2:
            raise ValueError('Positive counts and at least two Pick slots required')
        self.indices={k:np.flatnonzero(np.isin(episode_ids,v)) for k,v in pools.items()}
        if bool(pools['old']) != bool(old_count):raise ValueError('Old replay allocation disagrees with pool')
        self.old_count,self.new_count,self.pick_count=old_count,new_count,pick_count
        self.steps,self.seed,self.iteration=steps,seed,0
        self.correction_count=correction_count;self.correction_focus_count=correction_focus_count
        if ('corrections' in pools)!=bool(correction_count):raise ValueError('Correction allocation disagrees with pool')
        if correction_count:
            if type(correction_count) is not int or type(correction_focus_count) is not int or not 0<correction_focus_count<correction_count:raise ValueError('Invalid correction counts')
            focus=correction_focus_mask(episode_ids,frame_indices,pools['corrections'],correction_windows)
            mask=np.isin(episode_ids,pools['corrections'])
            del self.indices['corrections']
            self.indices.update(correction_focus=np.flatnonzero(mask&focus),correction_other=np.flatnonzero(mask&~focus))
            if len(self.indices['correction_focus'])<correction_focus_count or len(self.indices['correction_other'])<correction_count-correction_focus_count:raise ValueError('Insufficient correction phase windows')
        self.batch_size=old_count+new_count+pick_count+correction_count;self.drop_last=True
        for key,n in dict(old=old_count,new=new_count,pick_with=(pick_count+1)//2,pick_without=(pick_count+1)//2).items():
            if len(self.indices[key])<n:raise ValueError('Insufficient distinct windows: '+key)

    def __iter__(self):
        epoch,skip=self._position()
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,epoch]))
        for step in range(self.steps):
            extra=(epoch*self.steps+step)%2
            a=self.pick_count//2+(self.pick_count%2)*(1-extra)
            counts=dict(old=self.old_count,new=self.new_count,pick_with=a,pick_without=self.pick_count-a)
            if self.correction_count:
                counts.update(correction_focus=self.correction_focus_count,correction_other=self.correction_count-self.correction_focus_count)
            batch=np.concatenate([rng.choice(self.indices[k],n,replace=False) for k,n in counts.items()])
            rng.shuffle(batch)
            if step>=skip:yield batch.tolist()


def correction_focus_mask(episodes,frames,correction_ids,windows):
    if not isinstance(windows,dict) or windows.get('schema_version')!=1 or set(windows.get('episodes',{}))!={str(i) for i in correction_ids}:
        raise ValueError('Correction windows must cover correction episodes exactly')
    episodes=np.asarray(episodes);frames=np.asarray(frames)
    if frames.shape!=episodes.shape:raise ValueError('Frame indices missing for correction sampling')
    result=np.zeros(len(episodes),bool)
    for i in correction_ids:
        spec=windows['episodes'][str(i)];length=spec['length'];intervals=spec['intervals']
        if type(length) is not int or length<1 or not intervals:raise ValueError('Invalid correction length/intervals')
        actual=frames[episodes==i]
        if not np.array_equal(np.sort(actual),np.arange(length)):raise ValueError('Correction frame inventory differs from manifest')
        end=0
        for pair in intervals:
            if len(pair)!=2 or any(type(v) is not int for v in pair) or not end<=pair[0]<pair[1]<=length:raise ValueError('Invalid/overlapping correction interval')
            result|=(episodes==i)&(frames>=pair[0])&(frames<pair[1]);end=pair[1]
    return result


def loader_kwargs(dataset, kwargs, training, spec):
    if kwargs.get('sampler') is not None:
        raise ValueError('Replay sampling cannot override an existing episode-tail sampler')
    pools=load_pools(spec)
    episodes=dataset.hf_dataset.with_format('numpy',columns=['episode_index'])[:]['episode_index']
    if spec.get('pick_per_batch'):
        sampler=MultitaskBatchSampler(episodes,pools,spec['old_per_batch'],spec['new_per_batch'],
            spec['pick_per_batch'],training['steps'],training['seed'],
            **(dict(correction_count=spec['corrections_per_batch'],correction_focus_count=spec['correction_focus_per_batch'],
                correction_windows=json.loads(Path(spec['correction_windows']).read_text()),
                frame_indices=dataset.hf_dataset.with_format('numpy',columns=['frame_index'])[:]['frame_index']) if 'corrections' in pools else {}))
    else:
        sampler=ReplayBatchSampler(episodes,pools,spec['old_per_batch'],spec['new_per_batch'],
            training['steps'],training['seed'])
    if sampler.batch_size != training['batch_size'] or kwargs.get('batch_size') != sampler.batch_size:
        raise ValueError('Replay allocation disagrees with training batch size')
    result={k:v for k,v in kwargs.items() if k not in ('batch_size','shuffle','sampler','drop_last')}
    result['batch_sampler']=sampler
    return result
