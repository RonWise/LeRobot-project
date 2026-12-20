"""Checkpoint-bound real-coordinate evidence; no model, hardware or dataset edits."""
import json
from pathlib import Path
import shutil
from .evidence import digest

SOURCE_KIND = 'nominal_real_conversion_v1'
PROOF_FILES = frozenset(('coordinate_profile.json', 'follower_calibration.json',
    'episodes.csv', 'native_vectors.npz', 'source_inventory.json', 'conversion_audit.json'))
CHECKPOINT_FILES = {
    'so101_real_coordinate_profile.json': 'coordinate_profile.json',
    'so101_real_conversion_audit.json': 'conversion_audit.json',
}


def checked_file(path, expected):
    path = Path(path)
    if not path.is_file() or digest(path) != expected:
        raise ValueError('Real conversion evidence hash mismatch: ' + str(path))


def validate_evidence(spec, binding, evidence, *, expected=None):
    """Return real provenance or None for other data; never infer type from a copy.

    Source type and expected hashes come from the dataset-bound source contract.
    Resume/save must additionally compare with the provenance captured at startup.
    The initial checkpoint need not still exist when resuming.
    """
    root = Path(spec['dataset']['root'])
    source_path = root.with_name(root.name + '.diagnostics') / 'so101_contract.json'
    expected_sha = binding.get('datasets', {}).get('training', {}).get('source_contract_sha256')
    if expected_sha is not None:
        checked_file(source_path, expected_sha)
    source = json.loads(source_path.read_text()) if source_path.is_file() else {}
    if source.get('source_kind') != SOURCE_KIND:
        if expected is not None:
            raise ValueError('Real conversion provenance disappeared from source contract')
        return None
    if expected_sha is None:
        raise ValueError('Real conversion evidence has no dataset binding')
    evidence = Path(evidence)
    checked_file(evidence / 'source_contract.json', expected_sha)
    proof = source['conversion']
    if set(proof['files']) != PROOF_FILES or proof['mechanical_qualification'] != 'PROVISIONAL':
        raise ValueError('Incomplete real conversion evidence or invalid qualification')
    for name, sha in proof['files'].items():
        checked_file(evidence / 'real_conversion' / name, sha)
    initial_path = evidence / 'initial_checkpoint.json'
    if not initial_path.is_file():
        raise ValueError('Missing initial checkpoint provenance for real conversion')
    initial = json.loads(initial_path.read_text())
    if (initial.get('path') != str(Path(spec['policy']['path']).resolve())
        or initial.get('role') != spec['experiment']['initial_weights_role']
        or 'model.safetensors' not in initial.get('files', {})):
        raise ValueError('Initial checkpoint provenance disagrees with training specification')
    result = dict(source_contract_sha256=expected_sha, profile_id=proof['profile_id'],
        mechanical_qualification='PROVISIONAL', conversion_files=proof['files'], initial_checkpoint=initial)
    if expected is not None and result != expected:
        raise ValueError('Real conversion or initial checkpoint provenance changed')
    return result


def copy_checkpoint_evidence(provenance, evidence, staging):
    if provenance is None:
        return
    for target, source in CHECKPOINT_FILES.items():
        src = Path(evidence) / 'real_conversion' / source
        dest = Path(staging) / 'pretrained_model' / target
        sha = provenance['conversion_files'][source]
        checked_file(src, sha)
        shutil.copyfile(src, dest)
        checked_file(dest, sha)


def validate_checkpoint_evidence(provenance, checkpoint, manifest):
    if provenance is None:
        return
    if manifest.get('real_provenance') != provenance:
        raise ValueError('Checkpoint lacks matching real conversion/initial checkpoint provenance')
    for target, source in CHECKPOINT_FILES.items():
        relative = 'pretrained_model/' + target
        sha = provenance['conversion_files'][source]
        if manifest['files'].get(relative) != sha:
            raise ValueError('Checkpoint real conversion evidence is missing from committed hashes')
        checked_file(Path(checkpoint) / relative, sha)
