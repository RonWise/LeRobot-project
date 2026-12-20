"""Link local SO-101 inputs and expose only those paths to the Docker services."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {
    "S_dense500_90k": "090000",
    "R_planner_30k": "030000",
    "SR_dense500_90k_planner": "030000",
}


def inputs():
    for path in ("data/expert.npz", "models/vlm", "models/base"):
        yield path, path
    for model, step in LAYOUT.items():
        for path in ("pretrained_model", "training_state/so101_resume.json"):
            yield f"models/{model}/{path}", f"outputs/training/{model}/checkpoints/{step}/{path}"
    for path in ("lerobot", "lerobot.diagnostics", "summary.json", "coverage.csv"):
        yield f"data/sim/{path}", f"outputs/s569_dense_run/{path}"
    for path in ("real", "real.diagnostics", "pairs.json"):
        yield f"data/planner/{path}", f"outputs/day03_real/planner/{path}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local project or unmodified SO-101 transfer bundle")
    args = parser.parse_args()
    pairs = [(ROOT / dest, (args.source / src).resolve())
             for dest, src in inputs() if (args.source / src).exists()]
    if not pairs:
        parser.error("No SO-101 inputs found")
    for dest, src in pairs:
        if (dest.is_symlink() or dest.exists()) and dest.resolve() != src:
            parser.error(f"Refusing to replace {dest}")
    for dest, src in pairs:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(src)
        print(f"{dest.relative_to(ROOT)} -> {src}")
    # Absolute host symlinks need the same target in the containers.
    targets = {str((ROOT / dest).resolve(strict=True)) for dest, _ in inputs()
               if (ROOT / dest).is_symlink()}
    mounts = [dict(type="bind", source=p, target=p, read_only=True,
                   bind=dict(create_host_path=False)) for p in sorted(targets)]
    services = {name: dict(volumes=mounts) for name in ("simulation", "learning", "data")}
    (ROOT / "docker/compose.links.yaml").write_text(json.dumps({"services": services}, indent=2) + "\n")


if __name__ == "__main__":
    main()
