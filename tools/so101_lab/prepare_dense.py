"""Resolve a finished dense SIM export into the existing SO101 training format."""
import argparse
import csv
import json
import math
from pathlib import Path

import yaml

from openreal2sim.learning.so101.training.evidence import digest, save_json, simulation_test, validate_split
from openreal2sim.learning.so101.training.performance import select_probes
from openreal2sim.simulation.so101_layouts import KEY, ROOT, SCENE, check_profile


def stage_intervals(diagnostics):
    result=[]
    for i,r in enumerate(diagnostics):
        stage=r['stage']
        if result and result[-1]['stage']==stage:result[-1]['end']=i+1
        else:result.append(dict(stage=stage,start=i,end=i+1))
    return result


def read(path):
    return json.loads(path.read_text())


def export_rows(root, attempts):
    summary = read(root / "summary.json")
    if (summary["status"] != "complete" or summary["requested_episodes"] != attempts
            or summary["attempts"] != attempts or not summary.get("lerobot_dataset")):
        raise ValueError(f"Wait for a complete LeRobot export in {root} ({summary['status']})")
    with (root / "coverage.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if ({int(r["id"]) for r in rows} != set(range(attempts)) or len(rows) != attempts
            or any(r["attempted"] != "True" or r["success"] not in ("True", "False") for r in rows)):
        raise ValueError("Incomplete collection coverage")
    accepted = {int(r["id"]): r for r in rows if r["success"] == "True"}
    if not accepted or len(accepted) != summary["successes"]:
        raise ValueError("Inconsistent collection successes")
    return accepted


def partition_cases(dataset, cases):
    """Translate frozen collection case IDs to this export's LeRobot indices."""
    excluded = set(dataset["excluded_cases"])
    heldout = set(dataset["validation_cases"])
    planned = set(range(dataset["attempts"]))
    expected = planned - excluded
    if (not excluded <= planned or len(excluded) != len(dataset["excluded_cases"])
            or len(cases) != len(expected) or set(cases) != expected):
        raise ValueError("Export does not match the successful collection cases")
    if not heldout or not (heldout < expected) or len(heldout) != len(dataset["validation_cases"]):
        raise ValueError("Invalid or duplicate validation cases")
    return ([i for i, cid in enumerate(cases) if cid not in heldout],
            [i for i, cid in enumerate(cases) if cid in heldout])


def check_cameras(reference, sim, shapes):
    fields = ("scene_json_path", "cameras_config", "sensor_configs", "so101_wrist_profile",
              "render_camera_eye", "render_camera_target", "robot_base_pose")
    if (any(sim[k] != reference[k] for k in fields)
            or shapes != {"base_camera": [720, 1280, 3], "wrist_camera": [480, 640, 3]}):
        raise ValueError("Expected S569 front and LeLab wrist camera geometry")


def prepare(recipe, output):
    spec = yaml.safe_load(recipe.read_text())
    ds = spec["dataset"]
    root = Path(ds["root"]).parent
    accepted = export_rows(root, ds["attempts"])
    if digest(Path(spec["policy"]["path"]) / "model.safetensors") != spec["experiment"]["initial_weights_sha256"]:
        raise ValueError("Expected original lerobot/smolvla_base weights")
    if digest(ds["collection_manifest"]) != ds["collection_manifest_sha256"]:
        raise ValueError("Collection manifest changed since the split was frozen")
    manifest = yaml.safe_load(Path(ds["collection_manifest"]).read_text())
    if (manifest["metadata"]["coordinate_frame"] != "base_link"
            or manifest["metadata"]["required_source_config_sha256"] != digest(SCENE)
            or len(manifest["episodes"]) != ds["attempts"]):
        raise ValueError("Collection manifest does not match S569")
    sections = yaml.safe_load(SCENE.read_text())["local"]
    reference = sections[KEY]
    check_profile(reference)
    diag = root / "lerobot.diagnostics"
    contract = read(diag / "so101_contract.json")
    info = read(root / "lerobot/meta/info.json")
    mapping = {"observation.images.front": "base_camera", "observation.images.wrist": "wrist_camera"}
    shapes = {role: info["features"][key]["shape"] for key, role in mapping.items()}
    if (contract["cameras"] != mapping or info["robot_type"] != "so101_sim_provisional"
            or len(accepted) != len(contract["episodes"]) or info["total_episodes"] != len(accepted)):
        raise ValueError("Unexpected dense SIM export or camera mapping")

    test = simulation_test(SCENE.relative_to(ROOT))
    if len(test["keys"]) != 57:
        raise ValueError("Expected 57 S569 simulation test layouts")
    test_xy = {tuple(sections[k]["simulation"]["object_placements"]["blue_cube"]["position"][:2])
               for k in test["keys"]}
    workspace = manifest["metadata"]["workspace"]
    reserved = list(zip(workspace["reserved"], workspace["guards"], strict=True))
    groups, cases, candidates = {}, [], {}
    for i, row in enumerate(contract["episodes"]):
        folder = diag / f"episode_{i:06d}"
        meta = read(folder / "metadata.json")
        case = meta["case"]
        cid = case["id"]
        record = accepted.pop(cid, None)
        if (record is None or row["episode_index"] != i or not row["qualified"]
                or not meta["outcome"]["success"] or row["raw_source"] != record["artifact"]
                or row["frames"] != int(record["steps"]) or row["frames"] != meta["action_count"]):
            raise ValueError(f"Unmatched SIM export at episode {i}")
        expected = manifest["episodes"][cid]
        xy = [case["x"], case["y"]]
        if case["seed"] != expected["placement_seed"] or xy != expected["placement"]["position"][:2]:
            raise ValueError(f"Unexpected manifest placement at case {cid}")
        sim = yaml.safe_load((folder / "runtime_config.yaml").read_text())["local"][KEY]["simulation"]
        check_cameras(reference["simulation"], sim, meta["camera_shapes"])
        check_cameras(reference["simulation"], sim, shapes)
        if (any(math.dist(xy, centre) <= guard for centre, guard in reserved)
                or any(math.dist(xy, centre) <= .010 for centre in test_xy)):
            raise ValueError(f"Case {cid} enters a reserved region")
        groups[str(i)] = ",".join(f"{v:.6f}" for v in xy)
        cases.append(cid)
        stages = stage_intervals(read(folder / "diagnostics.json"))
        if not stages or stages[-1]["end"] != row["frames"]:
            raise ValueError(f"Stage length mismatch at case {cid}")
        candidates[i] = [dict(episode_index=i, frame_index=(s["start"] + s["end"] - 1) // 2,
                              stage=s["stage"]) for s in stages]

    train, val = partition_cases(ds, cases)
    split = dict(status="FROZEN", train=train, validation=val, test=[], groups=groups,
                 source_cases=cases, simulation_test=test, coordinate_frame="base_link",
                 source_contract_sha256=digest(diag / "so101_contract.json"))
    validate_split(split, range(len(cases)))
    seed = spec["validation"]["seed"]
    windows = spec["validation"]["windows_per_episode"]
    probes = dict(train=select_probes([r for i in train for r in candidates[i]], 96, seed),
                  validation=[r for i in val for r in select_probes(candidates[i], windows, seed + cases[i])])
    if len(probes["validation"]) != windows * len(val):
        raise ValueError("Insufficient validation windows")
    dest = output.parent
    save_json(dest / "split.json", split)
    save_json(dest / "pools.json", dict(old=[], new=train))
    save_json(dest / "probes.json", probes)
    spec["split_manifest"] = str(dest / "split.json")
    spec["validation"].update(manifest=str(dest / "probes.json"), manifest_sha256=digest(dest / "probes.json"))
    spec["replay_sampling"] = dict(manifest=str(dest / "pools.json"), sha256=digest(dest / "pools.json"),
                                   old_per_batch=0, new_per_batch=spec["training"]["batch_size"])
    output.write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f"[S569] {root} | train={len(train)} val={len(val)} "
          f"windows={len(probes['validation'])} | separate SIM test={len(test['keys'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.recipe, args.output)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
