"""Reproduce the Day 2 MPlib calibration offline. No serial, camera or motor I/O."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from openreal2sim.learning.so101.day2_home import PROFILE, TARGET_TICKS, sim_home
from openreal2sim.learning.so101.lab_deployment import cli, core
from . import day2_scene, vision

ROOT = Path(__file__).resolve().parents[2]
INTRINSICS = Path("configs/robot/lifecam.json")
TRACK = "mplib90"


class Corrected(core.Boundary):
    """LeLab's encoder transfer followed by the residual URDF angle correction."""

    def __init__(self, config, profile):
        super().__init__(ROOT / "configs/robot/profile.json", config["calibration_transfer"])
        self.delta = np.deg2rad(profile["delta_deg"])
        if list(self.names) != profile["order"] or self.delta.shape != (6,) or np.any(self.delta[4:]):
            raise ValueError("Unexpected joint order or roll/gripper correction")
        np.testing.assert_allclose(profile["delta_deg"], np.multiply(
            profile["scale"], profile["uncorrected_fit_deg"]), atol=1e-10, rtol=0)

    def model(self, native):
        return super().model(native) + self.delta

    def native(self, radians):
        return super().native(np.asarray(radians) - self.delta)


def load(session):
    p = core.read(PROFILE)
    for path, sha in p["files_sha256"].items():
        if core.digest(ROOT / path) != sha:
            raise ValueError(f"Reference input changed: {path}")
    c = cli.preflight(ROOT, session)["config"]
    for field in ("robot", "calibration_transfer", "absolute_limits_native", "cameras"):
        if c[field] != p[field]:
            raise ValueError(f"Day 2 and session differ: {field}. Check the physical setup.")
    if c["fps"] != p["control_hz"] or p["scale"] != .9:
        raise ValueError("Expected 20 Hz and the saved 90% profile")
    b = Corrected(c, p)
    bounds = core.joint_envelope(b, c, cli.robot_ranges(ROOT, b))
    np.testing.assert_allclose(bounds, p["model_limits_rad"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(cli.start_profile(ROOT, "S")["qpos_rad"], [p["home_s_rad"]], atol=1e-7)
    np.testing.assert_allclose(b.native(p["home_s_rad"]), p["home_target_native"], atol=1e-10, rtol=0)
    # The training manifest is float32. Compare the encodable targets on both paths.
    training = cli.fixed_home(ROOT, b, "S")
    np.testing.assert_array_equal(np.rint(b.mapping.encoder_ticks(training)), TARGET_TICKS)
    np.testing.assert_array_equal(p["home_s_rad"], sim_home())
    np.testing.assert_array_equal(np.rint(b.mapping.encoder_ticks(p["home_target_native"])), TARGET_TICKS)
    return p, c, b


def rebase(pairs, profile):
    """Row convention. Input marks are relative to the nominal CAD base."""
    from .day2_crosses import layout_path
    layout = core.read(layout_path(len(pairs)))["points"]
    xy = np.asarray([r["xy_mm"] for r in pairs], float)
    np.testing.assert_allclose(xy, [r["xy_mm"] for r in layout], atol=.01, rtol=0,
                               err_msg="Use nominal crosses. Do not apply the base shift twice.")
    x, y, z, yaw = profile["base_xyzyaw"]
    if z != 0:
        raise ValueError("This registration assumes a flat table")
    t = np.deg2rad(yaw)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return [dict(pixel=row["pixel"], xy_mm=pt.tolist())
            for row, pt in zip(pairs, (xy - [x, y]) @ rot, strict=True)]


class HomeRequired(ValueError):
    """The reading is valid but the arm needs a local HOME before replay."""


def calibrated_target(p, b):
    from openreal2sim.learning.so101.lab_deployment.home_feedback import _native
    ticks = np.rint(b.mapping.encoder_ticks(p["home_target_native"])).astype(int)
    return _native(b, ticks)


def measured_capture(path, p, c, b, *, verbose=True):
    """Validate a passive snapshot before choosing a local or routed return."""
    obs = core.read(path / "latest.json")
    if core.read(path / "result.json")["status"] != "READ_ONLY_CAPTURED":
        raise ValueError("Expected a complete observe capture")
    for role, spec in core.read("configs/robot/optics.json").items():
        if core.digest(path / f"{role}_latest.png") != obs["image_sha256"][role]:
            raise ValueError(f"Image changed: {role}")
        if obs["controls"][role] != spec["focus"]["evidence"]:
            raise ValueError(f"Check camera focus and zoom: {role}")
    if obs["profile_sha256"] != core.digest("configs/robot/profile.json"):
        raise ValueError("Capture profile differs")
    v = np.asarray(obs["native"])
    q = b.model(v)
    np.testing.assert_allclose(q - b.delta, obs["model_rad"], atol=1e-6)
    if verbose:
        print("Current minus corrected HOME S (deg x5, pp)", np.round(v - p["home_target_native"], 3))
    urdf = cli.robot_ranges(ROOT, b)
    core.check_home_positions(b, c, urdf, v)
    return v


def capture(path, p, c, b, *, verbose=True, prehome=False):
    v = measured_capture(path, p, c, b, verbose=verbose)
    q = b.model(v)
    urdf = cli.robot_ranges(ROOT, b)
    local = dict(c, home_native=p["home_target_native"])
    if prehome:
        # Project only the simulator start. Keep the actual reading in the capture.
        target = calibrated_target(p, b)
        core.home_plan(b, local, urdf, v, target)
        return b.model(target)
    try:
        core.require_home(b, v, local)
    except ValueError as exc:
        diff = v - local["home_native"]
        limits = np.array([np.degrees(c["home_tolerance_rad"])]*5+[c["home_gripper_tolerance_percent"]])
        outside = [f"{n} {x:+.2f} {unit}" for n, x, limit, unit in
                   zip(b.names, diff, limits, ["°"]*5+["п. п."], strict=True) if abs(x) > limit]
        if not outside:
            raise
        raise HomeRequired("Отклонение от HOME S вне допуска — " + ", ".join(outside)) from exc
    return q


def scene(args, p, c, b):
    prehome = getattr(args, "prehome", False)
    recovery = getattr(args, "recovery", False)
    fixed_home = getattr(args, "fixed_home", not recovery)
    if recovery and (prehome or fixed_home):
        raise ValueError("A correction must start at the observed pose")
    if recovery:
        q = b.model(measured_capture(args.capture, p, c, b))
    elif fixed_home:
        measured_capture(args.capture, p, c, b)
        q = np.asarray(sim_home())
    else:
        q = capture(args.capture, p, c, b, prehome=prehome)
    image = args.capture / "front_latest.png"
    data = core.read(args.points)
    pairs = day2_scene.checked_pairs(data, image, INTRINSICS, args.session)
    corrected = rebase(pairs, p)
    cam = vision.calibrate(core.read(INTRINSICS), day2_scene.BASE, corrected)
    out = args.folder
    if out.parent != Path("outputs") or out.exists():
        raise ValueError("Use a new outputs/<name> directory")
    reg = out.with_name(out.name + "_base_points.json")
    with reg.open("x") as f:
        json.dump(dict(source=data["source"], pairs=corrected), f, indent=2)
    x0, y0, x1, y1, thickness = args.table_mm or day2_scene.default_table_mm(p)
    options = day2_scene.parser().parse_args([
        "--image", str(image), "--points", str(reg), "--session", str(args.session),
        "--bounds-mm", *map(str, (x0, y0, x1, y1)), "--thickness-mm", str(thickness),
        "--output", str(out)])
    day2_scene.build(options)
    file = out / "scene.yaml"
    cfg = yaml.safe_load(file.read_text())
    section = cfg["local"][vision.KEY]
    section["simulation"]["robot_init_qpos"] = q.tolist()
    section["simulation"]["robot_init_qpos_noise"] = 0.
    section["expert"]["joint_limits_rad"] = p["model_limits_rad"]
    file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    inputs = ["scene.yaml", "camera.json", "objects.json", "simulation/scene.json", "simulation/table.glb"]
    if getattr(args, "training", False):
        from . import day3_appearance as appearance
        visual = out / "appearance"
        visual.mkdir()
        extra = getattr(args, "extra", ())
        other = appearance.recent_views(args.session, args.capture) if not extra and args.live else ()
        appearance.build(out, visual, args.session, (p, c, b), extra, other, plan=(args.capture, data))
        file.write_bytes((visual / "scene.yaml").read_bytes())
        inputs.extend(str(path.relative_to(out)) for path in visual.iterdir() if path.is_file())
    core.write(out / "day03.json", dict(capture=str(args.capture), points=str(args.points), prehome=prehome,
               fixed_home=fixed_home, recovery=recovery,
               profile=core.digest(PROFILE), session=core.digest(args.session/"config.json"),
               hashes={k:core.digest(out / k) for k in inputs}))
    print("Corrected pose (rad)", q, "camera residuals (mm)", np.round(cam["errors_mm"], 2))


def verify(folder, session, p, c, b, reference=False, *, recovery=False):
    from .replay import cli as replay, tracks
    ref = p["reference"]
    group = folder / "plan/group_000"
    source = group / "episode_0000/trajectory.npz"
    cam = core.read(folder / "camera.json")
    if reference:
        if core.digest(source) != ref["trajectory_sha256"] or core.digest(folder/"camera.json") != ref["camera_sha256"]:
            raise ValueError("Reference episode has changed")
        cap = Path(ref["initial_capture"])
        pairs = ref["original_pairs"]
        name = ref["track_name"]
    else:
        meta = core.read(folder / "day03.json")
        if meta["profile"] != core.digest(PROFILE) or meta["session"] != core.digest(session/"config.json"):
            raise ValueError("Profile or session changed after planning")
        for file, sha in meta["hashes"].items():
            if core.digest(folder / file) != sha:
                raise ValueError(f"Scene input changed: {file}")
        cap = Path(meta["capture"])
        pairs = day2_scene.checked_pairs(core.read(meta["points"]), cap/"front_latest.png", INTRINSICS, session)
        name = TRACK
    if recovery != (not reference and meta.get("recovery", False)):
        raise ValueError("Correction and ordinary replay cannot be interchanged")
    if not reference and meta.get("fixed_home"):
        if recovery:
            raise ValueError("Cannot reset a correction to HOME")
        measured_capture(cap, p, c, b, verbose=False)
        q0 = sim_home()
    elif recovery:
        q0 = b.model(measured_capture(cap, p, c, b, verbose=False))
    else:
        q0 = capture(cap, p, c, b, verbose=False, prehome=not reference and meta.get("prehome") is True)
    expected = vision.calibrate(core.read(INTRINSICS), day2_scene.BASE, rebase(pairs, p))
    np.testing.assert_allclose(cam["world_from_camera"], expected["world_from_camera"], atol=1e-7, rtol=0)
    result, = core.read(group / "outcomes.json")
    info = result["final_info"]
    if not result["success"] or info["forbidden"] or not all(info[k] for k in ("inside","supported","quiet","home","success")):
        raise ValueError("Incomplete simulation or forbidden contact")
    with np.load(source, allow_pickle=False) as raw:
        section = yaml.safe_load(str(raw["embedded_runtime_config_yaml"]))["local"][vision.KEY]
        sim = section["simulation"]
        cfg = yaml.safe_load((folder / "scene.yaml").read_text())["local"][vision.KEY]
        for field in ("robot_base_pose", "scene_json_path", "sim_config"):
            if sim[field] != cfg["simulation"][field]:
                raise ValueError(f"Simulation input changed: {field}")
        # Runtime configurations serialize joint positions as float32 and round XYZ to micrometres.
        np.testing.assert_allclose(sim["robot_init_qpos"], cfg["simulation"]["robot_init_qpos"], atol=1e-7, rtol=0)
        for obj in ("blue_cube", "red_plate"):
            if not reference and "appearance/appearance.json" in meta["hashes"]:
                for key in ("mesh_path", "collision_mesh_path", "render_material"):
                    if sim["object_placements"][obj].get(key) != cfg["simulation"]["object_placements"][obj].get(key):
                        raise ValueError(f"Different visual or collision input for {obj}: {key}")
            for key in ("position", "orientation"):
                np.testing.assert_allclose(sim["object_placements"][obj][key],
                    cfg["simulation"]["object_placements"][obj][key], atol=1e-6, rtol=0)
        np.testing.assert_allclose(section["release_offset_xy_m"], cfg["release_offset_xy_m"], atol=1e-6, rtol=0)
        if sim["sim_config"]["sim_freq"] != p["simulation_hz"]:
            raise ValueError("Expected 200 Hz simulation")
        np.testing.assert_allclose(section["expert"]["joint_limits_rad"], p["model_limits_rad"], atol=1e-7)
        np.testing.assert_allclose(raw["measured_state"][0], q0, atol=1e-6)
        if recovery:
            from openreal2sim.learning.so101.dagger.contract import command_digest
            proof = core.read(group/"recovery.json")
            np.testing.assert_allclose(proof["home_rad"], p["home_s_rad"], atol=1e-7, rtol=0)
            for receipt, goal in zip(proof["receipts"], raw["applied_action"], strict=True):
                if (receipt["success"] is not True or receipt["collisions"] or receipt["validation_samples"] < 1
                        or receipt["command_sha256"] != command_digest(goal)):
                    raise ValueError("Missing or invalid recovery collision check")
        x, u = tracks.from_sim(raw, b)
        if raw["clipping_flag"].any() or len(u) != result["steps"]:
            raise ValueError("Clipping or incomplete trajectory")
        np.testing.assert_allclose(b.model(u), raw["applied_action"], atol=1e-7)
    tracks.validate(b, c, x.astype("float32"), u.astype("float32"))
    urdf = cli.robot_ranges(ROOT, b)
    core.check_home_positions(b, c, urdf, u)
    ticks = b.mapping.driver_command(u.astype("float32"))[1]["encoder_ticks"]
    core.check_home_positions(b, c, urdf, b.from_ticks(ticks))
    path = folder / name
    if not reference and not path.exists():
        tracks.prepare(path, source, "sim", b, c)
    m, dataset, states, actions = tracks.load_track(path, b, c)
    np.testing.assert_array_equal(x.astype("float32"), states)
    np.testing.assert_array_equal(u.astype("float32"), actions)
    if reference and m["digest"] != ref["track_digest"]:
        raise ValueError("Reference command digest differs")
    replay.prepared_scene(folder, m)
    replay.check(name, b, c, folder)
    print("Verified", len(u), "actions at 20 Hz", m["digest"])
    return m, dataset, states, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=Path("outputs/lab/day02_lelab"))
    sub = parser.add_subparsers(dest="op", required=True)
    sub.add_parser("reference", help="Compare the archived run with the saved profile offline")
    pose = sub.add_parser("pose", help="Compare an observe capture with corrected HOME S")
    pose.add_argument("--capture", type=Path, required=True)
    build = sub.add_parser("scene", help="Build camera and scene from a fresh read-only capture")
    build.add_argument("--capture", type=Path, required=True)
    build.add_argument("--points", type=Path, required=True)
    build.add_argument("--table-mm", type=float, nargs=5, metavar=("XMIN","YMIN","XMAX","YMAX","H"),
                       help="Override the workspace and thickness from the MPlib profile")
    build.add_argument("--folder", type=Path, required=True)
    export = sub.add_parser("export", help="Verify successful simulation and prepare the native dataset")
    export.add_argument("--folder", type=Path, required=True)
    export.add_argument("--demo-report", action="store_true", help="Return offline verification to the host")
    export.add_argument("--paired", action="store_true", help="Export the verified SIM side of a demonstration")
    export.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the root of so101-course")
    p, c, b = load(args.session)
    if args.op == "reference":
        verify(Path(p["reference"]["folder"]), args.session, p, c, b, reference=True)
    elif args.op == "pose":
        capture(args.capture, p, c, b)
    elif args.op == "scene":
        scene(args, p, c, b)
    else:
        track = verify(args.folder, args.session, p, c, b, recovery=args.recovery)
        if args.paired:
            from .collect import Collector
            origin = core.read(args.folder / "source.json")
            if origin["task"] != c["task"]:
                raise ValueError("Task differs from session")
            # Resume the host's demo inside the container with the original lab exporter.
            parent = origin["parent"]
            if bool(parent) != args.recovery:
                raise ValueError("Recovery mode differs from the saved source")
            collector = Collector(argparse.Namespace(
                mode="demo", session=args.session, relaxed=origin["relaxed"],
                after_s=parent["attempt"] if parent else None))
            if collector.source != parent:
                raise ValueError("Source attempt changed after planning")
            collector.origin = origin
            collector.simulation(args.folder, track, b)
        if args.demo_report:
            core.write(args.folder / "demo_review.json",
                       dict(meta=track[0], last_native=track[3][-1].tolist()))


if __name__ == "__main__":
    main()
