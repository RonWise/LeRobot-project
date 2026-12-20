"""Evidence-producing wrapper around the pinned official SmolVLA BC trainer.

Usage: python -m openreal2sim.learning.so101.training.run --spec configs/train/R_planner_30k.yaml
Single GPU, canonical LeRobot v3.0. --resume latest continues a committed run;
--stop-after-step N pauses after checkpoint N without shortening the LR schedule.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from unittest.mock import patch
import numpy as np
import yaml
from .data import inspect_dataset, selected_stats, probe_indices, verify_source_contract, verify_real_train
from .evidence import (digest, save_json, JsonlLog, action_metrics, publish_permissions, evaluation_split,
                       probe_split, record_training_start)
from .instrument import diagnostic_context, CoreCapture
from .performance import (loader_options, trainer_torch, load_probe_manifest, ProbeCache,
                          fixed_noise, detailed_validation_due, exposure_record, resolve_probe_indices)

from .resume import (TrainingPaused, binding, commit_checkpoint, resolve_resume,
                     restore_training_rng, gaussian_cache, validate_stop_step,
                     archive_uncommitted, training_lock, snapshot_datasets, reconcile_checkpoint_log)

RENAME = {'observation.images.front': 'observation.images.camera1',
          'observation.images.wrist': 'observation.images.camera2'}


def as_json(value):
    if isinstance(value, dict): return {str(k): as_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [as_json(v) for v in value]
    if hasattr(value, 'tolist'): return value.tolist()
    return value


def load_spec(path, output_dir=None, *, allow_existing=False, data_only=False):
    spec = yaml.safe_load(Path(path).read_text())
    if output_dir is not None:spec['output_dir']=output_dir
    from .experiment_guard import validate as validate_experiment_guard
    validate_experiment_guard(spec)
    if spec.get('action_space'):
        from .action_space import check_action_space_dependencies
        check_action_space_dependencies()
    split = json.loads(Path(spec['split_manifest']).read_text())
    if split.get('status') not in ('FROZEN','SMOKE'):
        raise ValueError('Split is not frozen: review scene groups and held-out layouts first')
    contract = json.loads(Path(spec['contract']).read_text())
    profile_path = contract.get('coordinate_mapping', {}).get('profile')
    if profile_path:
        from ..embodiment import JointMapping
        JointMapping.load(profile_path).validate_policy_contract(contract)
    if spec['normalization'] not in ('train', 'checkpoint'):
        raise ValueError('Specify normalization: train or checkpoint')
    if spec['experiment']['domain'] not in ('real', 'sim', 'sim_to_real'):
        raise ValueError('Mixture training needs a separately qualified sampler')
    if spec['experiment']['domain'] == 'sim_to_real' and not data_only:
        if not Path(spec['parent_contract']).is_file():
            raise ValueError('Missing parent checkpoint contract: '+spec['parent_contract'])
        parent = json.loads(Path(spec['parent_contract']).read_text())
        for field in ('action', 'state', 'fps'):
            if parent[field] != contract[field]:
                raise ValueError('Sim-to-real requires identical data semantics/units first: '+field)
        if parent.get('coordinate_mapping', {}).get('profile_id') != contract.get('coordinate_mapping', {}).get('profile_id'):
            raise ValueError('Sim-to-real coordinate profile changed; qualify dataset migration first')
    if type(spec.get('mask_action_padding',False)) is not bool:
        raise ValueError('mask_action_padding must be boolean')
    t = spec['training']
    if set(t)-{'steps','batch_size','num_workers','seed','save_freq','log_freq','prefetch_factor','persistent_workers'}:
        raise ValueError('Unknown training fields; use --resume for continuation')
    loader_options(t)
    if spec.get('replay_sampling'):
        from .replay_sampling import load_pools
        sampling=spec['replay_sampling']
        load_pools(sampling,split['train'])
        if sampling['old_per_batch']+sampling['new_per_batch']+sampling.get('pick_per_batch',0)+sampling.get('corrections_per_batch',0)!=t['batch_size']:
            raise ValueError('Replay counts disagree with batch size')
    if spec.get('schema_version') != 1:
        raise ValueError('Unknown experiment schema')
    if any(t[k] <= 0 for k in ('steps', 'batch_size', 'save_freq', 'log_freq')):
        raise ValueError('Training and logging intervals must be positive')
    if split.get('train_only'):
        if 'validation' in spec or spec['experiment']['domain'] not in ('real','sim_to_real'):
            raise ValueError('train_only requires a REAL dataset and no validation settings')
    else:
        v = spec['validation']
        if v['every_steps'] <= 0 or v.get('windows_per_episode',3) < 1 or v['batch_size'] < 1:
            raise ValueError('Validation must contain fixed windows and a positive interval')
        for key in ('action_every_steps','plot_every_steps'):
            if v.get(key,v['every_steps'])<1 or v.get(key,v['every_steps'])%v['every_steps']:
                raise ValueError(key+' must be a positive multiple of every_steps')
        if v.get('cache_workers',2)<0 or v.get('cache_max_mib',2048)<=0:
            raise ValueError('Invalid validation cache budget')
        if v.get('manifest'):load_probe_manifest(v['manifest'],v['manifest_sha256'],probe_split(split))
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Evidence wrapper currently qualifies single-GPU training only')
    action_space=spec.get('action_space')
    if action_space and split.get('external_evaluation'):raise ValueError('External evaluation is qualified for joint absolute actions only')
    source_contract=json.loads(Path(action_space['source_contract']).read_text()) if action_space else contract
    info, rows, audit = inspect_dataset(spec['dataset']['root'], split, source_contract)
    if data_only or spec['experiment'].get('smoke',False):audit['scientific_comparison_eligible']=False
    audit['source_contract']=verify_source_contract(spec['dataset']['root'],source_contract,spec['dataset'].get('require_source_contract',False))
    if split.get('train_only'):
        audit['real_train']=verify_real_train(spec['dataset'],split,info,audit['source_contract'])
    if action_space:
        from .action_space import validate_action_space, validate_pair_protocol
        validate_pair_protocol(spec,split)
        info=validate_action_space(spec,contract,info)
        audit['action_space']=action_space['kind']
        audit['data_view']='Immutable source dataset; transformed action column in memory'
    if not set(RENAME).issubset(info['features']):
        raise ValueError('This experiment requires front AND wrist cameras')
    if data_only:
        audit['preflight_scope']='data only, parent checkpoint and output directory unchecked'
        return spec, split, contract, info, rows, audit
    checkpoint = Path(spec['policy']['path'])
    if not allow_existing and not (checkpoint/'model.safetensors').is_file():
        raise ValueError('Provide an existing local pretrained checkpoint')
    if Path(spec['output_dir']).exists() and not allow_existing:
        raise FileExistsError('Refusing to overwrite an existing experiment: '+spec['output_dir'])
    return spec, split, contract, info, rows, audit


def parameter_hashes(policy, all_parameters=False):
    import hashlib
    import torch
    return {n: {'shape': list(p.shape), 'dtype': str(p.dtype),
                'sha256': hashlib.sha256(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()}
            for n, p in policy.named_parameters() if all_parameters or not p.requires_grad}


class EvidenceRun:
    def __init__(self, spec, split, contract, info, rows, audit, *, resume_state=None, stop_after_step=None):
        self.spec, self.split, self.contract = spec, split, contract
        self.info, self.rows, self.audit = info, rows, audit
        self.path = Path(spec['output_dir'])/'evidence'
        self.started = time.perf_counter()
        self.exposure = Counter()
        self.samples = 0
        self.probes = {}
        self.probe_rows = {}
        self.pre = self.post = self.policy = None
        self.first_raw = None
        self.replay_pools = None
        self.correction_windows = None
        if spec.get('replay_sampling'):
            from .replay_sampling import load_pools
            self.replay_pools=load_pools(spec['replay_sampling'],split['train'])
            if spec['replay_sampling'].get('corrections_per_batch'):
                self.correction_windows=json.loads(Path(spec['replay_sampling']['correction_windows']).read_text())['episodes']
        self.capture = None
        self.last_gpu_poll = 0.
        self.gpu_telemetry = None
        self.resume_state=resume_state
        self.real_provenance=resume_state.get('real_provenance') if resume_state else None
        self.stop_after_step=stop_after_step
        self.sampler=None
        self.initial_path=self.path
        self.datasets_snapshot=(resume_state['_datasets_snapshot'] if resume_state else snapshot_datasets(spec,split))
        self.checkpoint_binding=binding(spec,split,contract,datasets=self.datasets_snapshot)
        if resume_state:
            self.initial_path=self.path/'resumes'/f"{resume_state['step']:06d}_{time.time_ns()}"
            self.started-=resume_state['wall_s']
            self.samples=resume_state['samples_seen']
            self.exposure=Counter({int(k):v for k,v in resume_state['episode_exposure'].items()})

    @property
    def initial_path(self):
        return getattr(self,'_initial_path',self.path)

    @initial_path.setter
    def initial_path(self,value):
        self._initial_path=value

    def bind_loader(self,loader):
        candidate=loader.batch_sampler
        self.sampler=candidate if hasattr(candidate,'state_dict') else None
        if self.resume_state and self.sampler is None:
            raise ValueError('Resume requires the deterministic replay sampler')

    def initialize(self):
        if self.resume_state:
            from .real_provenance import validate_evidence, validate_checkpoint_evidence
            proof=validate_evidence(self.spec,self.checkpoint_binding,self.path,expected=self.real_provenance)
            validate_checkpoint_evidence(proof,self.resume_state['checkpoint'],self.resume_state)
            self.real_provenance=proof
            archive_uncommitted(self.path,self.resume_state['step'],self.initial_path/'discarded')
            reconcile_checkpoint_log(self.path,self.resume_state)
            self.initial_path.mkdir(parents=True,exist_ok=True)
            save_json(self.initial_path/'resume.json',{
                'checkpoint':self.resume_state['checkpoint'],'step':self.resume_state['step'],
                'binding':self.checkpoint_binding,'pid':os.getpid()})
            self.train_log=JsonlLog(self.path/'train_metrics.jsonl')
            self.val_log=JsonlLog(self.path/'validation.jsonl')
            self.ckpt_log=JsonlLog(self.path/'checkpoints.jsonl')
            save_json(self.path/'status.json',{'status':'RESUMING','completed_updates':self.resume_state['step']})
            return
        self.path.mkdir(parents=True, exist_ok=False)
        profile_path=self.contract.get('coordinate_mapping',{}).get('profile')
        if profile_path:shutil.copyfile(profile_path,self.path/'coordinate_profile.json')
        save_json(self.path/'status.json', {'status':'INITIALIZING','completed_updates':0})
        if self.replay_pools is not None:
            save_json(self.path/'replay_pools.json',self.replay_pools)
        for name, value in [('experiment', self.spec), ('split', self.split), ('contract', self.contract),
                            ('split_audit', self.audit), ('dataset_info', self.info)]:
            save_json(self.path/(name+'.json'), value)
        print('[Evidence] Hashing dataset contents and pretrained weights...', flush=True)
        save_json(self.path/'dataset_inventory.json', self.datasets_snapshot['training']['inventory'])
        save_json(self.path/'dataset_binding.json', self.checkpoint_binding['datasets'])
        if self.split.get('external_evaluation'):
            ref=self.split['external_evaluation']
            save_json(self.path/'external_dataset_inventory.json',self.datasets_snapshot['external_evaluation']['inventory'])
            save_json(self.path/'external_split.json',evaluation_split(self.split))
        sidecar=Path(self.spec['dataset']['root']).with_name(Path(self.spec['dataset']['root']).name+'.diagnostics')
        if (sidecar/'so101_contract.json').exists():
            shutil.copyfile(sidecar/'so101_contract.json',self.path/'source_contract.json')
            source=json.loads((sidecar/'so101_contract.json').read_text())
            if source.get('source_kind') == 'nominal_real_conversion_v1':
                # Preserve the provisional physical mapping independently of the
                # unchanged six-radian policy interface and its normalizers.
                from .prepare_real import verify_conversion
                verify_conversion(self.spec['dataset']['root'], source)
                print('[Evidence] Real coordinate conversion verified; mechanical calibration remains PROVISIONAL.', flush=True)
                dest=self.path/'real_conversion';dest.mkdir()
                for name,sha in source['conversion']['files'].items():
                    if digest(sidecar/name)!=sha:raise ValueError('Real conversion evidence changed')
                    shutil.copyfile(sidecar/name,dest/name)
            if source.get('provenance'):
                provenance=sidecar/source['provenance']
                if digest(provenance)!=source['provenance_sha256']:raise ValueError('Provenance hash changed')
                shutil.copyfile(provenance,self.path/'source_provenance.json')
                # Freeze per-episode scene configs, rather than depending on mutable current config.
                for row in json.loads(provenance.read_text())['episodes']:
                    cfg=sidecar/'scenes'/Path(row['runtime_config_path']).name
                    if digest(cfg)!=row['runtime_config_sha256']:raise ValueError('Scene snapshot hash changed')
                    dest=self.path/'scene_configs'/cfg.name;dest.parent.mkdir(exist_ok=True)
                    shutil.copyfile(cfg,dest)
        if self.spec.get('action_space'):
            action=self.spec['action_space']
            for key in ('labels','urdf'):
                shutil.copyfile(action[key],self.path/Path(action[key]).name)
            if action.get('protocol'):shutil.copyfile(action['protocol'],self.path/'paired_protocol.json')
        if self.spec.get('validation',{}).get('manifest'):
            shutil.copyfile(self.spec['validation']['manifest'],self.path/'frozen_probe_manifest.json')
        parent = Path(self.spec['policy']['path'])
        save_json(self.path/'initial_checkpoint.json', {'path': str(parent.resolve()),
                  'role': self.spec['experiment']['initial_weights_role'],
                  'files': {p.name: digest(p) for p in parent.iterdir() if p.is_file()}})
        from .real_provenance import validate_evidence
        self.real_provenance=validate_evidence(self.spec,self.checkpoint_binding,self.path)
        versions = {p: importlib.metadata.version(p) for p in
                    ['torch', 'lerobot', 'transformers', 'accelerate', 'datasets', 'safetensors'] + (['scipy'] if self.spec.get('action_space') else [])}
        versions.update(python=sys.version, platform=platform.platform())
        save_json(self.path/'versions.json', versions)
        sources = list(Path(__file__).parent.glob('*.py')) + [
            Path(importlib.import_module('lerobot').__file__).parent/p for p in [
                'scripts/lerobot_train.py', 'policies/smolvla/modeling_smolvla.py',
                'policies/smolvla/configuration_smolvla.py', 'datasets/lerobot_dataset.py']]
        sources += [Path('openreal2sim/simulation/maniskill/so101_pickplace/evaluator.py'),
                    Path('openreal2sim/learning/so101/lab_toolkit/joints.py'),
                    Path('openreal2sim/learning/so101/embodiment.py'),
                    Path('openreal2sim/learning/so101/diagnostics/kinematics.py'),
                    *[Path('openreal2sim/learning/so101')/f for f in ('tcp_contract.py','scene_guard.py','bridge_server.py','bridge_protocol.py','evaluate_policy.py','policy_io.py')],
                    Path('openreal2sim/simulation/maniskill/so101_pickplace/env.py'),
                    Path('openreal2sim/simulation/maniskill/so101_pickplace/config.py')]
        save_json(self.path/'source_hashes.json', {str(p): digest(p) for p in sources if p.is_file()})
        for p in sources:
            if p.is_file():
                relative = Path(*p.parts[1:]) if p.is_absolute() else p
                dest = self.path/'sources'/relative
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        for args, name in [(['git','rev-parse','HEAD'], 'git_head.txt'),
                           (['git','status','--short'], 'git_status.txt'),
                           (['nvidia-smi'], 'gpu_at_start.txt')]:
            try:
                result = subprocess.run(args, capture_output=True, text=True, timeout=30)
                (self.path/name).write_text(result.stdout+result.stderr)
            except (OSError,subprocess.TimeoutExpired) as exc:
                (self.path/name).write_text('UNAVAILABLE: '+str(exc))
        save_json(self.path/'closed_loop.json', {'status':'NOT_RUN',
                  'reason':'Offline validation is not autonomous task success. Import every benchmark attempt separately.',
                  'hardware_mapping':'PROVISIONAL until lab qualification',
                  'same_sim_real_success_rule':'Requires a frozen benchmark and explicit physical evaluator; not asserted.'})
        self.train_log = JsonlLog(self.path/'train_metrics.jsonl')
        self.val_log = JsonlLog(self.path/'validation.jsonl')
        self.ckpt_log = JsonlLog(self.path/'checkpoints.jsonl')
        save_json(self.path/'status.json', {'status':'RUNNING','completed_updates':0})

    def dataset_hook(self, original, cfg):
        self.initialize()
        self.training_cfg=cfg
        cfg.save_pretrained(self.initial_path/'requested_training')
        dataset = original(cfg)
        dataset.meta.stats = selected_stats(cfg.dataset.root, self.split['train'], self.rows)
        if self.spec.get('action_space'):
            from .action_space import bind_actions, transformed_stats
            dataset=bind_actions(dataset,self.spec['action_space'])
            dataset.meta.stats['action']={k:np.asarray(v) for k,v in
                transformed_stats(self.spec['action_space'],self.split['train']).items()}
        self.stats = dataset.meta.stats
        save_json(self.initial_path/'train_only_stats.json', as_json(self.stats))
        save_json(self.initial_path/'normalization.json', {'source': self.spec['normalization'],
                  'training_episode_ids': self.split['train'],
                  'visual': 'IDENTITY; stored image summaries are not used to normalize pixels',
                  'numeric': 'exact float64 statistics of selected training rows',
                  'checkpoint_mode': 'If selected, saved checkpoint processors override these proposed train stats.'})
        if self.split.get('train_only'):
            return dataset
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        validation=self.spec['validation']
        plan=load_probe_manifest(validation['manifest'],validation['manifest_sha256'],probe_split(self.split)) if validation.get('manifest') else None
        remaining=int(validation.get('cache_max_mib',2048)*2**20)
        cache_bytes=0
        for name in ('train', 'validation'):
            external=self.split.get('external_evaluation') if name=='validation' else None
            root=external['root'] if external else cfg.dataset.root
            repo=external['repo_id'] if external else cfg.dataset.repo_id
            episodes=evaluation_split(self.split)[name] if external else self.split[name]
            backend=external['video_backend'] if external else cfg.dataset.video_backend
            ds = LeRobotDataset(repo, root=root, episodes=episodes,
                               delta_timestamps=dataset.delta_timestamps, video_backend=backend)
            if self.spec.get('action_space'):
                from .action_space import bind_actions
                ds=bind_actions(ds,self.spec['action_space'])
            if plan:
                # No RGB access needed to resolve identities. Frame indices are local to each episode.
                ids=resolve_probe_indices(ds.hf_dataset,plan[name])
                rows=deepcopy(plan[name])
            else:
                ids=probe_indices(ds.hf_dataset['episode_index'],validation.get('windows_per_episode',3))
                rows=[{'episode_index':int(ds.hf_dataset[i]['episode_index']),
                       'frame_index':int(ds.hf_dataset[i]['frame_index']),'stage':'UNANNOTATED'} for i in ids]
            for row in rows:row['dataset_root']=str(root)
            self.probe_rows[name]=rows
            if validation.get('cache',False):
                print(f'[Evidence] Cache {name}: {len(ids)} fixed RGB/state/action windows',flush=True)
                cached=ProbeCache(ds,ids,workers=validation.get('cache_workers',2),max_bytes=remaining)
                cache_bytes+=cached.bytes;remaining-=cached.bytes
                self.probes[name]=(cached,list(range(len(cached))))
            else:self.probes[name]=(ds,ids)
        save_json(self.initial_path/'probe_windows.json',self.probe_rows)
        save_json(self.initial_path/'probe_cache.json',{'enabled':validation.get('cache',False),'bytes':cache_bytes,
                  'rgb_storage':'lossless uint8 CPU cache','budget_mib':validation.get('cache_max_mib',2048)})
        return dataset

    def policy_hook(self, original, *args, **kwargs):
        policy = original(*args, **kwargs)
        self.policy = policy
        if self.spec.get('action_space'):
            if policy.config.chunk_size!=50:raise ValueError('Paired protocol freezes H=50')
            save_json(self.initial_path/'all_initial_parameters.json',parameter_hashes(policy,all_parameters=True))
        loaded_frozen = parameter_hashes(policy)
        self.frozen = self.resume_state['frozen_parameters'] if self.resume_state else loaded_frozen
        if loaded_frozen!=self.frozen:
            raise ValueError('Frozen model parameters changed across resume')
        save_json(self.initial_path/'frozen_before.json', self.frozen)
        save_json(self.initial_path/'architecture.json', {
            'total_parameters': sum(p.numel() for p in policy.parameters()),
            'trainable_parameters': sum(p.numel() for p in policy.parameters() if p.requires_grad),
            'trainable_names': [n for n,p in policy.named_parameters() if p.requires_grad],
            'H':policy.config.chunk_size,'K':policy.config.n_action_steps,
            'flow_inference_steps':policy.config.num_steps,
            'objective':'mean squared velocity error over B,H,max_action_dim (32 in this checkpoint)',
            'padding_note':('Explicit action_is_pad -> actions_id_pad adapter enabled; padded temporal targets have zero loss. Native loss denominator unchanged.' if self.spec.get('mask_action_padding',False) else 'Legacy objective: padded targets enter stock loss; valid-only coordinate metrics logged separately.'),
            'conditioning':'image tokens + language tokens + projected state prefix; no explicit reasoning tokens',
            'memory':'action deque and per-chunk prefix KV cache; no persistent episodic memory',
            'algorithm':'BC / conditional flow matching, not PPO',
        })
        (self.initial_path/'architecture.txt').write_text(str(policy))
        policy.config.save_pretrained(self.initial_path/'policy_config')
        # make_policy resolves features from the transformed dataset.
        self.training_cfg.policy=policy.config
        self.training_cfg.save_pretrained(self.initial_path/'resolved_training')
        return policy

    def processor_hook(self, original, **kwargs):
        if self.resume_state or self.spec['normalization'] == 'checkpoint':
            kwargs.pop('dataset_stats', None)
            kwargs['preprocessor_overrides'].pop('normalizer_processor', None)
            kwargs['postprocessor_overrides'].pop('unnormalizer_processor', None)
        self.pre, self.post = original(**kwargs)
        self.pre.save_pretrained(self.initial_path/'processors_initial')
        self.post.save_pretrained(self.initial_path/'processors_initial')
        class ObserveRaw:
            def __init__(inner, processor): inner.processor=processor
            def __call__(inner, raw):
                if self.first_raw is None:
                    self.save_example(raw)
                result = inner.processor(raw)
                from .padding import adapt_action_padding
                result = adapt_action_padding(result,self.spec.get('mask_action_padding',False),raw)
                if self.spec.get('replay_sampling', {}).get('corrections_per_batch'):
                    from .replay_sampling import preserve_window_metadata
                    result = preserve_window_metadata(result, raw)
                if not (self.initial_path/'batch_shapes.json').exists():
                    save_json(self.initial_path/'batch_shapes.json', {
                        k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in result.items() if hasattr(v,'shape')})
                    np.savez_compressed(self.initial_path/'preprocessed_first_sample.npz', **{
                        k: v[:1].detach().cpu().numpy() for k,v in result.items()
                        if hasattr(v,'shape') and not k.startswith('observation.images.')})
                return result
            def __getattr__(inner,key): return getattr(inner.processor,key)
        return ObserveRaw(self.pre), self.post

    def save_example(self, raw):
        from PIL import Image
        self.first_raw = {k: v[:1].detach().cpu().clone() if hasattr(v,'clone') else v[:1] for k,v in raw.items()}
        numeric = {}
        for k,v in self.first_raw.items():
            if k in RENAME:
                a=v[0].numpy()
                if a.ndim==4: a=a[-1]
                Image.fromarray((a.transpose(1,2,0)*255).round().clip(0,255).astype('uint8')).save(self.initial_path/(k+'.png'))
            elif hasattr(v,'numpy'):
                numeric[k]=v.numpy()
        np.savez_compressed(self.initial_path/'raw_first_sample.npz',**numeric)
        save_json(self.initial_path/'sample_semantics.json', {
            'task': self.first_raw['task'], 'fps':self.info['fps'],
            'state':'measured state at dataset timestamp; pre-action observation',
            'action':getattr(self,'contract',{}).get('action',{}).get('representation','absolute_joint_position_target')+' at t, chunk targets at t+i/fps',
            'video_alignment':'LeRobot timestamp lookup with episode offsets; camera acquisition skew is not measured by this dataset',
            'hardware_clock_sync':'NOT_QUALIFIED; matching row timestamps alone do not prove simultaneous exposures',
            'joint_contract':'contract.json','processed_shapes':'batch_shapes.json'})

    def resource_metrics(self):
        import torch
        import psutil
        process=psutil.Process()
        rss=process.memory_info().rss
        children=sum(p.memory_info().rss for p in process.children(recursive=True) if p.is_running())
        if time.perf_counter()-self.last_gpu_poll>10:
            r=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total',
                              '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
            self.gpu_telemetry=r.stdout.strip();self.last_gpu_poll=time.perf_counter()
        return {'rss_mib':rss/2**20,'children_rss_mib':children/2**20,
                'cuda_allocated_mib':torch.cuda.memory_allocated()/2**20,
                'cuda_reserved_mib':torch.cuda.memory_reserved()/2**20,
                'cuda_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                'nvidia_smi_cached':self.gpu_telemetry}

    def update_hook(self, original, tracker, policy, batch, optimizer, grad_clip_norm, **kwargs):
        import torch
        mixture=None
        if self.replay_pools is not None:
            from .replay_sampling import check_batch
            sampling=self.spec['replay_sampling']
            mixture=check_batch(batch['episode_index'].detach().cpu().reshape(-1).tolist(),
                                self.replay_pools,sampling['old_per_batch'],sampling['new_per_batch'],sampling.get('pick_per_batch',0),sampling.get('corrections_per_batch',0))
            if sampling.get('corrections_per_batch'):
                windows=self.correction_windows
                pairs=zip(batch['episode_index'].detach().cpu().reshape(-1).tolist(),batch['frame_index'].detach().cpu().reshape(-1).tolist())
                n=sum(any(a<=f<b for a,b in windows[str(e)]['intervals']) for e,f in pairs if str(e) in windows)
                if n!=sampling['correction_focus_per_batch']:raise ValueError('Wrong correction focus allocation')
                mixture['correction_focus']=n
        if self.capture is None:
            accelerator=kwargs['accelerator']
            if not self.resume_state:
                record_training_start(self.path)
            save_json(self.initial_path/'runtime.json', {
                'mixed_precision':accelerator.mixed_precision,'device':str(accelerator.device),
                'world_size':accelerator.num_processes,'optimizer':type(optimizer).__name__,
                'optimizer_groups':[{k:as_json(v) for k,v in g.items() if k!='params'} for g in optimizer.param_groups],
                'scheduler':as_json(kwargs['lr_scheduler'].state_dict()),
                'cudnn_benchmark':torch.backends.cudnn.benchmark,
                'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                'training_loader':{**self.spec['training'],**loader_options(self.spec['training'])}})
            if not self.resume_state and not self.split.get('train_only'):
                self.validate(0)
                self.queue_trace()
            def save_flow(arrays):
                np.savez_compressed(self.initial_path/'actual_training_flow_first_sample.npz', **arrays)
                save_json(self.initial_path/'fusion_shapes.json', self.capture.shapes)
            self.capture = CoreCapture(self.policy.model, save_flow)
            self.capture.__enter__()
            if self.resume_state:
                # Restore after initialization, worker startup, and preprocessing.
                restore_training_rng(self.resume_state['checkpoint'],self.resume_state)
                print(f"[Resume] Restored optimizer, scheduler, RNG and sampler at update {tracker.steps}",flush=True)
        lr_before = [g['lr'] for g in optimizer.param_groups]
        result = original(tracker, policy, batch, optimizer, grad_clip_norm, **kwargs)
        step=tracker.steps+1
        valid=~batch['action_is_pad']
        errors=self.capture.last[...,:len(self.contract['action']['names'])]
        valid_loss=errors[valid].mean(0).float().cpu().tolist()
        count=len(batch['action']);self.samples+=count
        delta=Counter(map(int,batch['episode_index'].detach().cpu().reshape(-1).tolist()))
        self.exposure.update(delta)
        record={'step':step,'loss':tracker.loss.val,'grad_norm':tracker.grad_norm.val,
                'grad_clip_threshold':grad_clip_norm,'gradient_was_clipped':bool(grad_clip_norm>0 and tracker.grad_norm.val>grad_clip_norm),
                'lr_used':lr_before,'lr_next':[g['lr'] for g in optimizer.param_groups],
                'update_s':tracker.update_s.val,'dataloading_s':tracker.dataloading_s.val,
                'wall_s':time.perf_counter()-self.started,'samples_seen':self.samples,
                **exposure_record(self.exposure,delta,step%self.spec['training']['log_freq']==0 or step==self.spec['training']['steps']),
                'batch_size':count,'replay_source_counts':mixture,'padding_fraction':float((~valid).float().mean()),
                'cfm_valid_joint_mse_normalized':dict(zip(self.contract['action']['names'],valid_loss)),
                'official_loss_details':as_json(result[1]),'resources':self.resource_metrics()}
        self.train_log.write(record)
        if not self.split.get('train_only') and (
                step % self.spec['validation']['every_steps']==0 or step==self.spec['training']['steps']):
            self.validate(step)
        save_json(self.path/'status.json',{'status':'RUNNING','completed_updates':step})
        return result

    def validate(self, step):
        import torch
        from torch.utils.data import DataLoader, Subset
        cfg=self.policy.config;vcfg=self.spec['validation']
        detailed=detailed_validation_due(vcfg,step,self.spec['training']['steps'])
        print(f'[Evidence] Fixed probes step={step}, full_action_chunks={detailed}',flush=True)
        with diagnostic_context(self.policy),torch.inference_mode():
            self.policy.eval()
            for name,(dataset,ids) in self.probes.items():
                started=time.perf_counter();self.policy.reset()
                preds=[];targets=[];valids=[];episodes=[];frames=[];states=[];loss_sum=0.;n=0
                loader=DataLoader(Subset(dataset,ids),batch_size=vcfg['batch_size'],shuffle=False,num_workers=0,
                                  generator=torch.Generator().manual_seed(vcfg['seed']))
                for raw in loader:
                    from .padding import adapt_action_padding
                    b=adapt_action_padding(self.pre(deepcopy(raw)),self.spec.get('mask_action_padding',False),raw);size=len(raw['action'])
                    rows=self.probe_rows[name][n:n+size]
                    noise,times=fixed_noise(rows,vcfg['seed'],cfg,self.policy.model)
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg.device=='cuda'):
                        loss,_=self.policy.forward(b,noise=noise,time=times)
                        if detailed:
                            observation={k:v for k,v in raw.items() if k.startswith('observation.') or k=='task'}
                            chunk=self.policy.predict_action_chunk(self.pre(observation),noise=noise)
                            predicted=self.post(chunk)
                    loss_sum+=float(loss)*size;n+=size
                    if detailed:
                        preds.append(predicted.float().cpu().numpy());targets.append(raw['action'].numpy())
                        valids.append((~raw['action_is_pad']).numpy())
                        episodes.append(raw['episode_index'].numpy());frames.append(raw['frame_index'].numpy())
                        states.append(raw['observation.state'].numpy())
                record={'step':step,'split':name,'windows':n,'fixed_noise_cfm_loss':loss_sum/n,
                        'action_error':None,'offline_only':True,'full_action_chunks':detailed}
                if detailed:
                    arrays={'prediction':np.concatenate(preds),'target':np.concatenate(targets),'valid':np.concatenate(valids),
                            'episode_index':np.concatenate(episodes),'frame_index':np.concatenate(frames),
                            'observation_state':np.concatenate(states),
                            'window_start_stage':np.array([r['stage'] for r in self.probe_rows[name]])}
                    dest=self.path/'predictions';dest.mkdir(exist_ok=True)
                    np.savez_compressed(dest/f'{name}_{step:06d}.npz',**arrays)
                    def metrics(mask,h):
                        return action_metrics(arrays['prediction'][mask,:h],arrays['target'][mask,:h],arrays['valid'][mask,:h],
                                              self.contract['action']['names'],self.contract['action']['units'])
                    record['action_error']={str(h):metrics(slice(None),h) for h in sorted({1,cfg.n_action_steps,cfg.chunk_size})}
                    if self.spec.get('action_space'):
                        from .action_space import task_space_metrics
                        from ..tcp_contract import URDFKinematics
                        acfg=self.spec['action_space'];model=URDFKinematics(acfg['urdf'])
                        def geometry(mask,h):
                            return task_space_metrics(arrays['prediction'][mask,:h],arrays['target'][mask,:h],
                                arrays['valid'][mask,:h],acfg['kind'],model)
                        record['task_space_error']={str(h):geometry(slice(None),h)
                            for h in sorted({1,cfg.n_action_steps,cfg.chunk_size})}
                        save_json(dest/f'{name}_{step:06d}_geometry_groups.json',
                            {key:{str(value):geometry(arrays[key]==value,cfg.n_action_steps)
                             for value in np.unique(arrays[key])} for key in ('window_start_stage','episode_index')})
                    record['padding_fraction']=float(1-arrays['valid'].mean())
                    groups={key:{str(value):metrics(arrays[key]==value,cfg.n_action_steps) for value in np.unique(arrays[key])}
                            for key in ('window_start_stage','episode_index')}
                    save_json(dest/f'{name}_{step:06d}_groups.json',{'horizon':cfg.n_action_steps,**groups,
                              'stage_semantics':'Group by window start; future targets may cross a stage boundary'})
                record['elapsed_s']=time.perf_counter()-started
                self.val_log.write(record)
                print(f"[Evidence] {name}: {n} windows, CFM={loss_sum/n:.6f}, {record['elapsed_s']:.1f}s",flush=True)
        if step%vcfg.get('plot_every_steps',vcfg['every_steps'])==0 or step==self.spec['training']['steps']:
            from .report import render_curves
            render_curves(self.path)

    def queue_trace(self):
        import torch
        from torch.utils.data import default_collate
        with diagnostic_context(self.policy),torch.inference_mode():
            self.policy.eval();self.policy.reset();torch.manual_seed(self.spec['validation']['seed'])
            ds,ids=self.probes['validation'];raw=default_collate([ds[ids[0]]])
            obs={k:v for k,v in raw.items() if k.startswith('observation.') or k=='task'}
            rows=[];chunks=[];original=self.policy._get_action_chunk
            def record(*a,**k):
                chunk=original(*a,**k);chunks.append(self.post(chunk).float().cpu().numpy());return chunk
            with patch.object(self.policy,'_get_action_chunk',record):
                for tick in range(self.policy.config.n_action_steps+1):
                    before=len(chunks);start=time.perf_counter()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        action=self.post(self.policy.select_action(self.pre(deepcopy(obs))))
                    torch.cuda.synchronize()
                    rows.append({'tick':tick,'timestamp_s':tick/self.info['fps'],'new_chunk':len(chunks)>before,
                                 'chunk_id':len(chunks)-1,'chunk_offset':tick%self.policy.config.n_action_steps,
                                 'queue_remaining':len(self.policy._queues['action']),
                                 'latency_s':time.perf_counter()-start,'command':action.float().cpu().tolist()})
            save_json(self.path/'control_trace.json',{'kind':'fixed-observation diagnostic, not environment rollout',
                      'overlap_policy':'execute first K entries; discard H-K tail; no temporal averaging',
                      'commands':rows})
            np.savez_compressed(self.path/'control_chunks.npz',chunks=np.concatenate(chunks))

    def checkpoint_hook(self, original, **kwargs):
        p=Path(kwargs['checkpoint_dir']);step=kwargs['step']
        if self.samples!=step*self.spec['training']['batch_size'] or sum(self.exposure.values())!=self.samples:
            raise ValueError('Committed sample count differs from optimizer updates')
        frozen_verified=None
        if step==self.spec['training']['steps']:
            frozen_verified=parameter_hashes(self.policy)==self.frozen
            if not frozen_verified:raise ValueError('Frozen model parameters changed before final checkpoint')
        from .real_provenance import validate_evidence, copy_checkpoint_evidence
        proof=validate_evidence(self.spec,self.checkpoint_binding,self.path,
                                expected=getattr(self,'real_provenance',None))
        state={'step':step,'binding':self.checkpoint_binding,
               'frozen_parameters':self.frozen,'frozen_parameters_unchanged':frozen_verified,
               'sampler':self.sampler.state_dict(completed_batches=step) if self.sampler is not None else None,
               'samples_seen':self.samples,'episode_exposure':dict(self.exposure),
               'wall_s':time.perf_counter()-self.started,'gaussian_cache':gaussian_cache()}
        if proof is not None:state['real_provenance']=proof
        def save(staging):
            original(**dict(kwargs,checkpoint_dir=staging))
            save_json(staging/'pretrained_model'/'so101_policy_contract.json',self.contract)
            copy_checkpoint_evidence(proof,self.path,staging)
            if self.spec.get('action_space'):
                save_json(staging/'pretrained_model'/'so101_action_space.json',self.spec['action_space'])
        committed=commit_checkpoint(p,save,state)
        self.ckpt_log.write({'step':step,'path':str(p),'files':committed['files']})
        publish_permissions(p,Path.cwd())
        if self.stop_after_step is not None and step>=self.stop_after_step and step<self.spec['training']['steps']:
            from lerobot.utils.train_utils import update_last_checkpoint
            update_last_checkpoint(p)
            print(f'[Checkpoint] Complete checkpoint at {step}; pausing without changing the LR horizon',flush=True)
            raise TrainingPaused(str(p))

    def finish(self, error=None, *, paused=False):
        if self.capture is not None:self.capture.__exit__(None,None,None)
        if not self.path.exists():return
        status={'status':'FAILED' if error else ('PAUSED' if paused else 'COMPLETE'), 'error':error,'wall_s':time.perf_counter()-self.started,
                'completed_updates':json.loads((self.path/'status.json').read_text()).get('completed_updates',0) if (self.path/'status.json').exists() else 0,
                'samples_seen':self.samples,'scientific_comparison_eligible':self.audit['scientific_comparison_eligible']}
        if self.policy is not None and hasattr(self,'frozen'):
            after=parameter_hashes(self.policy)
            save_json(self.path/'frozen_after.json',after)
            status['frozen_parameters_unchanged']=after==self.frozen
            if not status['frozen_parameters_unchanged']:
                status['status']='FAILED';status['error']='Frozen parameter hashes changed'
        save_json(self.path/'status.json',dict(status,status='FINALIZING' if not error else 'FAILED'))
        try:
            save_json(self.path/'episode_exposure_final.json',dict(getattr(self,'exposure',{})))
            from .report import render_curves, write_index
            render_curves(self.path);write_index(self.path)
            publish_permissions(self.path.parent,Path.cwd())
            save_json(self.path/'status.json',status)
            publish_permissions(self.path/'status.json',Path.cwd())
        except BaseException as exc:
            status.update(status='FAILED',error=status['error'] or type(exc).__name__+': '+str(exc))
            save_json(self.path/'status.json',status)
            raise
        if not error and status['status']=='FAILED':raise RuntimeError(status['error'])


def finalize_completed_run(spec, state, audit):
    """Repair the terminal log/report transaction without loading/training a policy."""
    if state.get('frozen_parameters_unchanged') is not True:
        raise ValueError('Final checkpoint lacks a successful frozen parameter verification')
    from lerobot.utils.train_utils import update_last_checkpoint
    from .report import render_curves, write_index
    started=time.perf_counter()
    root=Path(spec['output_dir']);evidence=root/'evidence'
    archive=evidence/'resumes'/f"finalize_{state['step']:06d}_{time.time_ns()}"/'discarded'
    status={'status':'FINALIZING','completed_updates':state['step'],
            'samples_seen':state['samples_seen'],'wall_s':state['wall_s'],
            'scientific_comparison_eligible':audit['scientific_comparison_eligible'],
            'frozen_parameters_unchanged':True,'finalize_only':True,'error':None}
    try:
        archive_uncommitted(evidence,state['step'],archive)
        save_json(evidence/'status.json',status)
        reconcile_checkpoint_log(evidence,state)
        update_last_checkpoint(Path(state['checkpoint']))
        save_json(evidence/'frozen_after.json',state['frozen_parameters'])
        save_json(evidence/'episode_exposure_final.json',state['episode_exposure'])
        render_curves(evidence);write_index(evidence)
        publish_permissions(root,Path.cwd())
        status.update(status='COMPLETE',wall_s=state['wall_s']+time.perf_counter()-started)
        save_json(evidence/'status.json',status)
        publish_permissions(evidence/'status.json',Path.cwd())
    except BaseException as exc:
        status.update(status='FAILED',error=type(exc).__name__+': '+str(exc))
        save_json(evidence/'status.json',status)
        raise
    print(f"[Resume] Finalized complete checkpoint {state['step']}; no optimizer updates executed",flush=True)


def run(spec_path, output_dir=None, *, resume=None, stop_after_step=None):
    root=output_dir or yaml.safe_load(Path(spec_path).read_text())['output_dir']
    with training_lock(root):
        return _run(spec_path,output_dir,resume=resume,stop_after_step=stop_after_step)


def _run(spec_path, output_dir=None, *, resume=None, stop_after_step=None):
    spec,split,contract,info,rows,audit=load_spec(spec_path, output_dir,allow_existing=resume is not None)
    if (resume is not None or stop_after_step is not None) and not spec.get('replay_sampling'):
        raise ValueError('Pause/resume requires the qualified deterministic replay sampler')
    resume_state=resolve_resume(spec,split,contract,resume) if resume is not None else None
    validate_stop_step(stop_after_step,resume_state['step'] if resume_state else 0,
                       spec['training']['steps'],spec['training']['save_freq'])
    if importlib.metadata.version('lerobot')!='0.4.4':
        raise RuntimeError('This observer is qualified for the pinned LeRobot 0.4.4 only')
    if resume_state and resume_state['step']==spec['training']['steps']:
        return finalize_completed_run(spec,resume_state,audit)
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.policies import PreTrainedConfig
    import lerobot.scripts.lerobot_train as trainer
    from accelerate import Accelerator
    policy_path=Path(resume_state['checkpoint'])/'pretrained_model' if resume_state else Path(spec['policy']['path'])
    cfg_policy=PreTrainedConfig.from_pretrained(policy_path)
    cfg_policy.pretrained_path=policy_path;cfg_policy.push_to_hub=False
    cfg_policy.n_action_steps=spec['policy']['n_action_steps']
    if cfg_policy.type!='smolvla' or cfg_policy.device!='cuda':
        raise ValueError('Qualified configuration is SmolVLA on CUDA')
    if any(str(v.value)!='IDENTITY' for k,v in cfg_policy.normalization_mapping.items() if str(k.value if hasattr(k,'value') else k)=='VISUAL'):
        raise ValueError('This evidence path expects VISUAL IDENTITY normalization')
    for key,value in spec['policy'].get('overrides',{}).items():
        if key not in ('optimizer_lr','scheduler_warmup_steps','scheduler_decay_steps','scheduler_decay_lr'):
            raise ValueError('Unsupported explicit policy override: '+key)
        setattr(cfg_policy,key,value)
    ds=DatasetConfig(repo_id=spec['dataset']['repo_id'],root=spec['dataset']['root'],episodes=split['train'],
                     video_backend=spec['dataset']['video_backend'],use_imagenet_stats=False)
    ds.image_transforms.enable=False
    cfg=TrainPipelineConfig(dataset=ds,policy=cfg_policy,output_dir=Path(spec['output_dir']),
                            eval_freq=0,rename_map=RENAME,**{k:v for k,v in spec['training'].items() if k not in ('prefetch_factor','persistent_workers')})
    if resume_state:
        cfg=TrainPipelineConfig.from_pretrained(policy_path)
        cfg.resume=True;cfg.policy=cfg_policy;cfg.dataset=ds;cfg.output_dir=Path(spec['output_dir'])
        cfg.eval_freq=0
    evidence=EvidenceRun(spec,split,contract,info,rows,audit,resume_state=resume_state,stop_after_step=stop_after_step)
    with ExitStack() as stack:
        stack.enter_context(patch.object(trainer,'torch',trainer_torch(trainer.torch,spec['training'],
            replay_sampling=spec.get('replay_sampling'),
            sampler_state=resume_state['sampler'] if resume_state else None,on_loader=evidence.bind_loader)))
        for name,hook in [('make_dataset',evidence.dataset_hook),('make_policy',evidence.policy_hook),
                          ('make_pre_post_processors',evidence.processor_hook),('update_policy',evidence.update_hook),
                          ('save_checkpoint',evidence.checkpoint_hook)]:
            original=getattr(trainer,name)
            def wrapped(*args,_hook=hook,_original=original,**kwargs):return _hook(_original,*args,**kwargs)
            stack.enter_context(patch.object(trainer,name,wrapped))
        argv=[sys.argv[0]]
        if resume_state:argv.append('--config_path='+str(policy_path/'train_config.json'))
        stack.enter_context(patch.object(sys,'argv',argv))
        try:
            trainer.train(cfg,accelerator=Accelerator(mixed_precision='bf16',step_scheduler_with_optimizer=False))
        except TrainingPaused:
            evidence.finish(paused=True)
        except BaseException as exc:
            evidence.finish(type(exc).__name__+': '+str(exc));raise
        else:evidence.finish()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',required=True)
    parser.add_argument('--output-dir',help='New experiment directory; existing directories are never overwritten')
    parser.add_argument('--resume',metavar='CHECKPOINT',help='Continue the same run from latest or its checkpoint directory; never resets optimizer')
    parser.add_argument('--stop-after-step',type=int,help='Pause at a checkpoint boundary; full training/scheduler budget stays unchanged')
    parser.add_argument('--preflight',action='store_true',help='Validate dataset/split/contract without starting training')
    parser.add_argument('--data-only',action='store_true',help='Check the dataset before the parent checkpoint exists (preflight only)')
    args=parser.parse_args()
    if args.data_only and (not args.preflight or args.resume is not None or args.stop_after_step is not None):
        parser.error('--data-only requires --preflight without resume or pause')
    if args.preflight:
        spec,split,contract,_,_,audit=load_spec(args.spec,args.output_dir,allow_existing=args.resume is not None,
                                               data_only=args.data_only)
        if (args.resume is not None or args.stop_after_step is not None) and not spec.get('replay_sampling'):
            raise ValueError('Pause/resume requires the qualified deterministic replay sampler')
        if args.resume is not None:
            state=resolve_resume(spec,split,contract,args.resume)
            audit['resume']={'checkpoint':state['checkpoint'],'completed_updates':state['step'],
                             'finalize_only':state['step']==spec['training']['steps']}
            if audit['resume']['finalize_only'] and state.get('frozen_parameters_unchanged') is not True:
                raise ValueError('Final checkpoint lacks a successful frozen parameter verification')
        validate_stop_step(args.stop_after_step,audit.get('resume',{}).get('completed_updates',0),
                           spec['training']['steps'],spec['training']['save_freq'])
        print(json.dumps(audit,indent=2))
    else:run(args.spec,args.output_dir,resume=args.resume,stop_after_step=args.stop_after_step)


if __name__=='__main__':main()
