"""Read-only dataset inspection and statistics for explicitly selected episodes."""
from pathlib import Path
import json
import numpy as np
import pyarrow.dataset as pads
from .evidence import numeric_stats, validate_contract, validate_split, digest, evaluation_split


def inspect_dataset(root, split, contract):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0':
        raise ValueError('Training evidence reader requires the canonical v3.0 dataset; convert v2.1 first')
    rows = pads.dataset(str(root / 'meta/episodes'), format='parquet').to_table().to_pylist()
    result = validate_split(split, [r['episode_index'] for r in rows])
    validate_contract(contract, info['features'], info['fps'])
    result['frames'] = {k: sum(r['length'] for r in rows if r['episode_index'] in split[k])
                        for k in ('train', 'validation', 'test')}
    if split.get('external_evaluation'):
        ref=split['external_evaluation']
        if Path(ref['root']).resolve()==root.resolve():raise ValueError('External evaluation must use another dataset')
        external_info,external_rows,external_audit=inspect_dataset(ref['root'],evaluation_split(split),contract)
        for key in ('fps','robot_type'):
            if external_info.get(key)!=info.get(key):raise ValueError('External dataset mismatch: '+key)
        for key in ('observation.state','action'):
            if external_info['features'][key]!=info['features'][key]:raise ValueError('External feature mismatch: '+key)
        result['external_evaluation']=dict(root=ref['root'],split_sha256=ref['split_sha256'],
            validation_episodes=external_audit['episodes']['validation'],test_episodes=external_audit['episodes']['test'],
            contract=verify_source_contract(ref['root'],contract,require=True))
        result['local_episodes']=dict(result['episodes'])
        for key in ('validation','test'):
            result['frames'][key]=external_audit['frames'][key]
            result['episodes'][key]=external_audit['episodes'][key]
    result['duration_s'] = {k: v / info['fps'] for k, v in result['frames'].items()}
    return info, rows, result


def verify_real_train(dataset, split, info, proof):
    """Bind the all-train split to one approved physical export, including episode order."""
    path = Path(dataset['root']).parent / 'pairs.json'
    if not path.is_file() or digest(path) != split.get('pairs_sha256'):
        raise ValueError('Missing or changed REAL pairs.json')
    pairs = json.loads(path.read_text())
    if not proof.get('dataset_hash_bound') or pairs['contracts']['real'] != proof['sha256']:
        raise ValueError('Unbound REAL export or mismatched source contract')
    source = json.loads(Path(proof['path']).read_text())
    kind = dataset.get('kind')
    if (kind not in ('planner', 'correction') or info['robot_type'] != 'so101_follower'
            or source.get('source_kind') != 'paired_mplib_real'
            or source.get('status') != 'OPERATOR_ACCEPTED_PAIR'):
        raise ValueError('Expected accepted REAL planner or correction episodes')
    profile = digest(dataset['profile'])
    episodes = pairs['episodes']
    if len(episodes) != len(split['train']) or info['total_episodes'] != len(episodes):
        raise ValueError('Incomplete REAL training set')
    for i, row in enumerate(episodes):
        if (row['episode_index'] != i or row['id'] != split['groups'][str(i)]
                or row['kind'] != kind or (row['parent'] is not None) != (kind == 'correction')
                or row['profile'] != profile):
            raise ValueError(f'Unexpected REAL source, kind or profile for episode {i}')
    return dict(kind=kind, pairs_sha256=split['pairs_sha256'], profile_sha256=profile)


def selected_numeric_stats(root, episode_ids):
    table = pads.dataset(str(Path(root) / 'data'), format='parquet').to_table(
        columns=['episode_index', 'action', 'observation.state'],
        filter=pads.field('episode_index').isin(episode_ids))
    if set(table['episode_index'].to_pylist()) != set(episode_ids):
        raise ValueError('Train episodes missing from numerical data')
    return {k: numeric_stats(table[k].to_pylist()) for k in ('action', 'observation.state')}


def selected_stats(root, episode_ids, episode_rows):
    from lerobot.datasets.compute_stats import aggregate_stats
    per_episode = []
    for row in episode_rows:
        if row['episode_index'] not in episode_ids:
            continue
        stats = {}
        for k, v in row.items():
            if k.startswith('stats/'):
                feature, statistic = k[6:].rsplit('/', 1)
                stats.setdefault(feature, {})[statistic] = np.asarray(v)
        per_episode.append(stats)
    stats = aggregate_stats(per_episode)
    # Exact float64 variance/quantiles on train rows; never use full-dataset normalizers.
    stats.update({k: {s: np.asarray(v) for s, v in values.items()}
                  for k, values in selected_numeric_stats(root, episode_ids).items()})
    return stats


def file_inventory(root):
    """Hash content once at startup, including video. Originals remain read-only."""
    root = Path(root)
    return {str(p.relative_to(root)): {'bytes': p.stat().st_size, 'sha256': digest(p)}
            for category in ('meta', 'data', 'videos')
            for p in sorted((root / category).rglob('*')) if p.is_file()}


def probe_indices(episode_indices, windows_per_episode):
    if windows_per_episode < 1:
        raise ValueError('windows_per_episode must be positive')
    indices = []
    eps = np.asarray(episode_indices)
    for ep in sorted(set(eps.tolist())):
        candidates = np.flatnonzero(eps == ep)
        indices.extend(candidates[np.unique(np.linspace(0, len(candidates)-1,
                         min(windows_per_episode, len(candidates))).astype(int))].tolist())
    return indices


def verify_source_contract(root, contract, require=False):
    """Cross-check units against exporter evidence, not a second self-declaration.

    Merged datasets additionally bind the sidecar to all official dataset files.
    Legacy real data without export evidence remain explicitly unverified.
    """
    root=Path(root);sidecar=root.with_name(root.name+'.diagnostics')/'so101_contract.json'
    if not sidecar.exists():
        if require:raise ValueError('Source contract required for this experiment')
        return {'verified':False,'reason':'No exporter contract; legacy source requires explicit qualification'}
    source=json.loads(sidecar.read_text())
    if source.get('units')=='absolute_urdf_radians':
        for key in ('action','state'):
            if contract[key]['units']!=['rad']*len(source['joint_order']):
                raise ValueError('Source units mismatch: '+key)
            if contract[key]['names']!=source['joint_order']:raise ValueError('Source joint order mismatch')
        if source['fps']!=contract['fps']:raise ValueError('Source fps mismatch')
        if source.get('label')!='commanded_joint_target':raise ValueError('Source action representation mismatch')
    else:
        raise ValueError('Unqualified exporter units: '+str(source.get('units')))
    inventory=source.get('dataset_inventory')
    if inventory is not None and file_inventory(root)!=inventory:
        raise ValueError('Source dataset content hash mismatch')
    conversion = {}
    if source.get('source_kind') == 'nominal_real_conversion_v1':
        from .prepare_real import verify_conversion
        conversion = verify_conversion(root, source)
    return {'verified':True,'path':str(sidecar),'sha256':digest(sidecar),
            'dataset_hash_bound':inventory is not None, **conversion}
