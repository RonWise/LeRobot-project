"""Validate the parent episodes of a saved intervention protocol."""
import json
from .contract import ROOT, local_path


def repo_path(path):
    p=local_path(path).resolve()
    try:return str(p.relative_to(ROOT))
    except ValueError:raise ValueError('DAgger artifacts must be within shared /app: '+str(p))


def validate_parents(plan):
    parent=plan['parent'];split=json.loads(local_path(parent['split']).read_text())
    pools=json.loads(local_path(parent['pools']).read_text())
    rows=json.loads(local_path(parent['provenance']).read_text())['episodes']
    by_id={r['episode_index']:r for r in rows}
    if len(by_id)!=len(rows):raise ValueError('Duplicate provenance episode')
    eligible=set(split['train']) & set(pools['new'])
    if eligible & (set(split['validation'])|set(split['test'])):raise ValueError('TRAIN split overlaps held-out parents')
    seen=set()
    for c in plan['cases']:
        i=c['parent_episode']
        if type(i) is not int or c['parent_split']!='train' or i not in eligible or i not in by_id:
            raise ValueError('Only original TRAIN Pick & Place parents are eligible')
        if i in seen:raise ValueError('Duplicate parent')
        seen.add(i);r=by_id[i]
        if r['case_id']!=c['parent_case'] or r['task_instruction']!=plan['instruction']:
            raise ValueError('Changed parent lineage or instruction')
        if plan['source_hashes'].get(c['config'])!=r['runtime_config_sha256']:
            raise ValueError('Attempt scene differs from saved parent scene')
