"""Measure the frozen S569 test set through the regular make inference target."""
import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

import yaml

from openreal2sim.learning.so101.training.evidence import digest, save_json
from openreal2sim.learning.so101.scene_guard import section_signature
from tools.so101_lab.sr_policy import SharedPolicy

SCENE = Path("configs/scenes/s569.yaml")
SETTINGS = Path("configs/inference.yaml")


def read(path):
    return json.loads(path.read_text())


def project_path(path):
    # Python 3.12 mkdtemp returns an absolute host path. Docker works from /app.
    # Preserve symlink names such as models/ which are mounted separately.
    path = Path(os.path.abspath(path)).relative_to(Path.cwd())
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", str(path)):
        raise ValueError(f"Unsupported Make path: {path}")
    return path


def plan_batches(keys, sections, size):
    """Keep test order and share a GPU scene across cube and plate XY/yaw changes."""
    batches = []
    previous = None
    for key in keys:
        signature = section_signature(sections[key], per_env_plate=True)
        if signature != previous or len(batches[-1]) == size:
            batches.append([])
        batches[-1].append(key)
        previous = signature
    return batches


def protocol(checkpoint, scene, settings, *, max_steps=None, batch_size=None, action_steps=None, relaxed=False):
    checkpoint, scene, settings = map(project_path, (checkpoint, scene, settings))
    split_path = Path("configs/scenes/s569_test.json")
    frozen = read(split_path)
    if digest(scene) != frozen["scene_sha256"]:
        raise ValueError("SR requires the frozen S569 scene")
    keys = frozen["keys"]
    config = yaml.safe_load(scene.read_text())
    if len(set(keys)) != 57 or len(keys) != 57 or not set(keys).issubset(config["local"]):
        raise ValueError("Expected the 57 distinct S569 test layouts")
    options = yaml.safe_load(settings.read_text())
    params = {k: options[k] for k in ("seed", "policy_seed", "action_steps", "action_chunk_mode", "max_steps")}
    if max_steps is not None:
        params["max_steps"] = max_steps
    if action_steps is not None:
        params["action_steps"] = action_steps
    if type(params["action_steps"]) is not int or not 1 <= params["action_steps"] <= 50:
        raise ValueError("S569 SmolVLA requires 1 <= action_steps <= 50")
    if relaxed:
        # Leave existing strict protocols resumable.
        params["relaxed"] = True
    if batch_size is None:
        batch_size = options.get("sr_batch_size", 1)
    if any(type(n) is not int or n < 1 for n in (params["max_steps"], batch_size)):
        raise ValueError("max_steps and sr_batch_size must be positive integers")
    if batch_size > 1 and params["action_chunk_mode"] != "fixed":
        raise ValueError("Batched SR requires fixed chunks. Use SR_BATCH_SIZE=1 for RTC.")
    cfg = dict(checkpoint=str(checkpoint), model_sha256=digest(checkpoint / "model.safetensors"),
                config=str(scene), scene_sha256=digest(scene), settings_path=str(settings), settings=params,
                split_sha256=digest(split_path), keys=keys)
    # Keep serial runs compatible with the original protocol on disk.
    if batch_size > 1:
        cfg.update(batch_size=batch_size, batch_layout="per_env_plate",
                   batches=plan_batches(keys, config["local"], batch_size))
    return cfg


def output_path(cfg):
    checkpoint = Path(cfg["checkpoint"])
    name = checkpoint.name
    if name == "pretrained_model" and checkpoint.parent.parent == Path("models"):
        name = checkpoint.parent.name
    elif name == "pretrained_model" and len(checkpoint.parents) >= 3:
        name = f"{checkpoint.parents[2].name}_{checkpoint.parent.name}"
    suffix = f"_b{cfg['batch_size']}" if cfg.get("batch_size", 1) > 1 else ""
    if cfg["settings"]["max_steps"] != 1000:
        suffix += f"_steps{cfg['settings']['max_steps']}"
    if cfg.get("batch_layout") == "per_env_plate":
        suffix += "_plates"
    if cfg["settings"]["action_steps"] != 20:
        suffix += f"_k{cfg['settings']['action_steps']}"
    if cfg["settings"].get("relaxed"):
        suffix += "_relaxed"
    return Path("outputs/sr") / f"S569_{name}_{cfg['model_sha256'][:12]}{suffix}"


def result(folder, key, cfg):
    manifest = read(folder / "run_manifest.json")
    status = read(folder / "status.json")
    execution = read(folder / "execution_protocol.json")
    meta = read(folder / "rollouts/episode_0000/metadata.json")
    outcome = meta["outcome"]
    args = manifest["arguments"]
    settings = cfg["settings"]
    batch = next((b for b in cfg.get("batches", []) if key in b), [key])
    if (execution.get("num_envs", 1) != len(batch) or execution.get("slot", 0) != batch.index(key)
            or execution.get("batch_keys", [key]) != batch):
        raise ValueError(f"Wrong batch or slot: {folder}")
    if (status["status"] != "COMPLETE" or status["episodes"] != 1
            or manifest["key"] != key or manifest["model"]["model_sha256"] != cfg["model_sha256"]
            or args["config_path"] != cfg["config"] or args["key"] != key
            or any(args.get(k) != v for k, v in settings.items())
            or args.get("relaxed", False) != settings.get("relaxed", False)
            or execution.get("relaxed", False) != settings.get("relaxed", False)
            or execution["seed"] != settings["policy_seed"]
            or execution["mode"] != settings["action_chunk_mode"]
            or execution["action_steps"] != settings["action_steps"]
            or execution["wrist_profile"] != "lelab"
            or any(execution["response"][k] != "lelab" for k in ("policy_timing", "gripper_response"))
            or outcome.get("discarded") or outcome["reason"] not in ("success", "terminal_or_horizon")
            or type(outcome["success"]) is not bool or not 0 < meta["action_count"] <= settings["max_steps"]):
        raise ValueError(f"Incomplete or inconsistent S569 result: {folder}")
    return dict(key=key, success=outcome["success"], actions=meta["action_count"], path=str(folder))


def summarize(rows, total, *, relaxed=False):
    wins = sum(r["success"] for r in rows)
    report = dict(successes=wins, completed=len(rows), total=total,
                  sr=wins/total if len(rows) == total else None, episodes=rows)
    if relaxed:
        report["relaxed"] = True
    return report


def run_batch(cfg, root, batch, policy, *, progress, resume):
    # Never combine individual slots from different attempts. A process may
    # have exited after closing all recorders but before updating summary.json.
    attempt = 1
    while True:
        suffix = "" if attempt == 1 else f"_attempt_{attempt}"
        folders = [root / (key + suffix) for key in batch]
        if not any(path.exists() for path in folders):
            break
        if resume:
            try:
                complete = [result(path, key, cfg) for path, key in zip(folders, batch)]
            except (FileNotFoundError, KeyError, ValueError):
                pass
            else:
                print(f"Recovered {len(complete)} completed episodes", flush=True)
                return complete
        attempt += 1
    args = f"--headless --output_dir {folders[0]} --sr-batch {progress}"
    args += f" --action_steps {cfg['settings']['action_steps']}"
    if cfg["settings"].get("relaxed"):
        args += " --relaxed"
    for key, folder in zip(batch[1:], folders[1:]):
        args += f" --batch-slot {key} {folder}"
    subprocess.run(["make", "inference", f"CHECKPOINT={cfg['checkpoint']}", f"CONFIG={cfg['config']}",
                    f"SR_POLICY_SOCKET={policy.socket()}",
                    f"SETTINGS={cfg['settings_path']}", f"KEY={batch[0]}",
                    f"MAX_STEPS={cfg['settings']['max_steps']}", f"ARGS={args}"], check=True)
    return [result(path, key, cfg) for path, key in zip(folders, batch)]


def measure(cfg, root, limit=None):
    root = project_path(root)
    if len(root.parts) < 2 or root.parts[0] != "outputs":
        raise ValueError("Use a dedicated directory under outputs/")
    root.mkdir(exist_ok=True, parents=True)
    total = len(cfg["keys"])
    batches = cfg.get("batches") or [[k] for k in cfg["keys"]]
    if limit is not None:
        # main() isolates a truncated batch in a separate protocol.
        selected = set(cfg["keys"][:limit])
        batches = [batch for batch in batches if batch[-1] in selected]
    steps = cfg["settings"]["max_steps"]
    relaxed = cfg["settings"].get("relaxed", False)
    print(f"[SR] S569 | {cfg['checkpoint']} | max_steps={steps} | batch_size={cfg.get('batch_size', 1)}"
          f" | K={cfg['settings']['action_steps']} | score={'relaxed' if relaxed else 'strict'}"
          f" | batches={len(batches)} | {root}", flush=True)
    with (root / ".lock").open("a") as lock, closing(SharedPolicy(cfg["checkpoint"])) as policy:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, summary = root / "protocol.json", root / "summary.json"
        resume = manifest.exists()
        if resume and read(manifest) != cfg:
            raise ValueError(f"Different protocol already in {root}. Choose a new --out.")
        if not manifest.exists():
            save_json(manifest, cfg)
        rows = read(summary)["episodes"] if summary.exists() else []
        if len(rows) > total or any(result(Path(row["path"]), key, cfg) != row
                                    for row, key in zip(rows, cfg["keys"])):
            raise ValueError(f"Saved results do not match {manifest}")
        report = summarize(rows, total, relaxed=relaxed)
        save_json(summary, report)
        offset = 0
        for index, batch in enumerate(batches, 1):
            offset += len(batch)
            if offset <= len(rows):
                continue
            if len(rows) != offset - len(batch):
                raise ValueError("Incomplete batch in saved summary")
            progress = f"{index}/{len(batches)}"
            label = f"[SR] batch {progress}"
            span = f"{len(rows)+1}-{offset}" if len(batch) > 1 else str(offset)
            print(f"{label} | episodes {span}/{total} | B={len(batch)} | {' '.join(batch)}", flush=True)
            started = time.monotonic()
            results = run_batch(cfg, root, batch, policy, progress=progress, resume=resume)
            rows.extend(results)
            report = summarize(rows, total, relaxed=relaxed)
            save_json(summary, report)
            wins = sum(r["success"] for r in results)
            print(f"{label} done | batch_successes={wins}/{len(batch)} | completed={len(rows)}/{total}"
                  f" | successes={report['successes']} | {time.monotonic()-started:.1f}s", flush=True)
        if report["sr"] is not None:
            metric = f"Placement SR (relaxed, K={cfg['settings']['action_steps']})" if relaxed else "SR"
            print(f"{metric} = {report['successes']}/{total} = {report['sr']:.2%}", flush=True)
        print(summary)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max_steps", "--max-steps", type=int)
    parser.add_argument("--action_steps", "--action-steps", type=int, help="Override the executed chunk length K")
    parser.add_argument("--relaxed", action="store_true", help="Score sustained placement without final arm constraints")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, choices=range(1, 58), metavar="N",
                        help="Stop after the first N completed test cases, counting earlier results")
    args = parser.parse_args()
    cfg = protocol(args.checkpoint, args.scene, args.settings, max_steps=args.max_steps, batch_size=args.batch_size,
                   action_steps=args.action_steps, relaxed=args.relaxed)
    root = args.out or output_path(cfg)
    if args.limit and "batches" in cfg:
        # A smoke test may cut a batch. Isolate that altered numerical protocol.
        end = cfg["keys"][args.limit - 1]
        for index, batch in enumerate(cfg["batches"]):
            if end in batch and end != batch[-1]:
                cut = batch.index(end) + 1
                cfg["batches"][index:index+1] = [batch[:cut], batch[cut:]]
                if not args.out:
                    root = root.with_name(root.name + f"_limit{args.limit}")
                break
    measure(cfg, root, args.limit)


if __name__ == "__main__":
    main()
