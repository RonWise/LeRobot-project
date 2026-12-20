"""Project-owned sidecars next to a standard LeRobot dataset, never inside it.

For a dataset /run/lerobot, use /run/lerobot.diagnostics. Readers retain support
for the old embedded layout. Copy both siblings to preserve full simulation
replay; LeRobot training needs only the dataset directory.
"""
import argparse
import json
from pathlib import Path


CONTRACT = 'so101_contract.json'


def diagnostics_path(root):
    root = Path(root)
    return root.with_name(root.name + '.diagnostics')


def read_diagnostics_path(root):
    root = Path(root)
    external, legacy = diagnostics_path(root), root/'diagnostics'
    if external.exists() and legacy.exists():
        raise ValueError(f'Ambiguous diagnostics: both {external} and {legacy} exist')
    return external if external.exists() else legacy


def load_contract(root):
    path = read_diagnostics_path(root)/CONTRACT
    if not path.exists():
        path = Path(root)/'meta'/CONTRACT
    return json.loads(path.read_text()) if path.exists() else {}


def migrate_diagnostics(root):
    """Move an existing export without copying or changing standard dataset files.

    No overwrites. Moving the contract into the old diagnostics directory first
    lets the directory rename publish all project artifacts together. Failure
    rolls that preparatory move back. Repeating a completed migration is a no-op.
    Only call on a completed, inactive export.
    """
    root = Path(root).resolve()
    if not (root/'meta/info.json').is_file():
        raise ValueError(f'Not a LeRobot dataset: {root}')
    source, target = root/'diagnostics', diagnostics_path(root)
    contract = root/'meta'/CONTRACT
    for path in (source, target, contract):
        if path.is_symlink():
            raise ValueError(f'Refusing symlink artifact: {path}')
    moved = source.exists() or contract.exists()
    if not moved:
        return dict(dataset=str(root), diagnostics=str(target) if target.is_dir() else None, moved=False)
    if target.exists() or (contract.exists() and (source/CONTRACT).exists()):
        raise FileExistsError(f'Conflicting diagnostics; no files moved: {target}')
    created = not source.exists()
    source.mkdir(exist_ok=True)
    contract_moved = False
    try:
        if contract.exists():
            contract.rename(source/CONTRACT)
            contract_moved = True
        source.rename(target)
    except BaseException:
        if contract_moved:
            (source/CONTRACT).rename(contract)
        if created:
            source.rmdir()
        raise
    return dict(dataset=str(root), diagnostics=str(target), moved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, action='append', required=True,
                        help='Completed dataset root; repeat for multiple exports')
    args = parser.parse_args()
    for root in args.dataset:
        print(json.dumps(migrate_diagnostics(root)), flush=True)


if __name__ == '__main__':
    main()
