"""Mandatory, content-bound protocol for explicitly paired real training runs."""
from copy import deepcopy
import json
from pathlib import Path
import yaml
from .evidence import digest
from .resume import runtime_snapshot


def recipe(spec):
    result = deepcopy(spec)
    result.pop('experiment_guard', None)
    return result


def validate(spec):
    experiment = spec.get('experiment', {})
    required = (experiment.get('domain') in ('real', 'sim_to_real')
                and bool(experiment.get('comparison_group')))
    reference = spec.get('experiment_guard')
    if not reference:
        if required:
            raise ValueError('Paired real experiment requires experiment_guard')
        return None
    path = Path(reference['path'])
    if not path.is_file() or digest(path) != reference['sha256']:
        raise ValueError('Frozen experiment manifest changed or is missing')
    plan = json.loads(path.read_text())
    if plan.get('schema_version') != 1 or plan.get('comparison_group') != experiment.get('comparison_group'):
        raise ValueError('Frozen experiment comparison group/schema changed')
    member = plan.get('recipes', {}).get(experiment.get('name'))
    if not member or recipe(spec) != member['spec']:
        raise ValueError('Frozen experiment recipe changed')
    for row in plan['recipes'].values():
        peer = yaml.safe_load(Path(row['path']).read_text())
        if recipe(peer) != row['spec'] or peer.get('experiment_guard') != reference:
            raise ValueError('Frozen experiment peer recipe/guard changed: ' + row['path'])
    if not plan.get('files') or not plan.get('runtime', {}).get('sources'):
        raise ValueError('Frozen experiment has no input/runtime bindings')
    for name, sha in plan['files'].items():
        p = Path(name)
        if not p.is_file() or digest(p) != sha:
            raise ValueError('Frozen experiment input changed: ' + name)
    current = runtime_snapshot()
    if current != plan['runtime']:
        changed = [key for key in ('sources', 'versions', 'python') if current.get(key) != plan['runtime'].get(key)]
        raise ValueError('Frozen experiment runtime changed: ' + ', '.join(changed))
    return plan
