#!/usr/bin/env python3
"""Native LeRobot replay or explicit instrumented diagnostics. Check is offline."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SO101_VISIT_ROOT", HERE.parents[2])).resolve()
sys.path[:0] = [str(ROOT), str(HERE.parent)]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("PYNPUT_BACKEND", "dummy")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from openreal2sim.learning.so101.lab_deployment import cli as visit, runtime
from openreal2sim.learning.so101.lab_deployment.core import (
    device_lock,
    hardware_bounds,
    require_home,
    command_gate,
    StopRequested,
    write,
)
from replay.tracks import load_track, prepare
from replay import native
from replay.player import GuardedReplay, OfflineFollower, run_official
from replay.metrics import compare, positions
from replay.capture import Capture


def track(name, directory=None):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid track name")
    return (directory or ROOT / "outputs/replay") / name


def show(m, b, q, u, c):
    xyz = positions(b, q)
    print(f"{m['repo_id']} | {len(q)} actions at {m['fps']} Hz | {len(q) / m['fps']:.2f} s")
    print("Start, deg x5 and gripper %:", dict(zip(b.names, np.round(q[0], 3).tolist())))
    print("Max step:", np.round(m["max_step"], 2), "saturated gripper rows:", m["gripper_saturated"])
    # This forecast uses recorded states. The runtime limit uses live encoder readings.
    limits = c.get("max_relative_target")
    if limits and all(limits.get(k) is not None for k in b.names):
        exceeded = np.abs(u - q) > np.array([limits[k] for k in b.names])
        if exceeded.any():
            print("WARNING: reference target minus observed state exceeds max_relative_target at",
                  dict(zip(b.names, exceeded.sum(0).tolist())), "frames per joint. Native replay uses the configured LeRobot limit. Diagnostics stop before a limited write.")
    print("Reference XYZ, first to last observation (mm):", np.round(xyz[-1] - xyz[0], 2), flush=True)


def check(name, b, c, directory=None):
    m, ds, q, u = load_track(track(name, directory), b, c)
    show(m, b, q, u, c)
    sink = SimpleNamespace(emit=lambda *a, **kw: None)
    driver = GuardedReplay(OfflineFollower(b, q), b, c, q, u, sink, lambda: False)
    run_official(driver, ds, offline=True)
    print("OFFLINE OK", name, driver.index, "HF commands, no device connection", flush=True)


def camera_observation(robot, c):
    return runtime.camera_observation(robot, c)[0]


def verify_optics(c, sink):
    lens = visit.LensCorrection(ROOT, c["cameras"], "off", verify_all=True)
    sink.emit("optics_verified", controls=lens.check_controls(),
              profiles_sha256=lens.metadata["profiles_sha256"])


def prepared_scene(folder, meta):
    """Reuse the reviewed MPlib trajectory, re-detecting both objects before native replay."""
    import cv2
    import yaml
    from tools.so101_lab import vision
    from openreal2sim.learning.so101.lab_deployment.core import digest

    folder = Path(folder)
    group = folder / "plan/group_000"
    source = group / "episode_0000/trajectory.npz"
    if meta["kind"] != "sim" or meta["source"]["sha256"] != digest(source):
        raise ValueError("This track does not belong to the selected plan")
    outcome, = vision.read(group / "outcomes.json")
    if outcome["success"] is not True:
        raise ValueError("The simulation did not finish successfully")
    with np.load(source, allow_pickle=False) as raw:
        config = yaml.safe_load(str(raw["embedded_runtime_config_yaml"]))
    key, = config["keys"]
    sim = config["local"][key]["simulation"]
    camera = vision.read(folder / "camera.json")
    if camera.get("type") != "measured" or camera["base"] != sim["robot_base_pose"]:
        raise ValueError("Plan camera frame differs from the simulated robot base")
    # Compare against poses embedded in the trajectory, even if objects.json was edited.
    from tools.so101_lab.day2_scene import yaw
    layout = {key: dict(xy=obj["position"][:2], yaw=yaw(obj["orientation"]))
              for key, obj in sim["object_placements"].items()}
    vision.validate_layout(sim, layout, require_table=True)

    def verify(obs):
        current = vision.detect(camera, cv2.cvtColor(obs["front"], cv2.COLOR_RGB2BGR))
        write(folder / ("before_motion_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"), current)
        vision.require_fresh(layout, current, sim=sim)
        print("Положение кубика и площадки сверено с планом.", flush=True)

    return verify


def physical(args, s, b, c, m, ds, q, u, *, verify_scene=None):
    execute = args.command in ("run", "diagnose")
    if execute and (not args.operator_present or not sys.stdin.isatty()):
        raise ValueError("run requires an operator at an interactive terminal and --operator-present")
    requested = False

    def stopped():
        return requested or os.path.lexists(s / "STOP")

    def halt(*_):
        nonlocal requested
        requested = True

    if stopped():
        raise StopRequested("Session STOP exists")
    # Use the same prior operator qualification as HOME and policy execution.
    pre = visit.preflight(ROOT, s, armed=execute)
    if pre["config"] != c:
        raise ValueError("Session changed during preparation")
    out = s / "replays" / (datetime.now().strftime("%Y%m%d_%H%M%S_%f_") + args.command + "_" + args.name)
    out.mkdir(parents=True, exist_ok=False)
    print("Log:", out, flush=True)
    write(
        out / "request.json",
        dict(track=m, profile_id=pre["profile_id"], session_config=c, mode=args.command),
    )
    sink = visit.sink_at(out / "telemetry.jsonl")
    old = signal.signal(signal.SIGTERM, halt)
    recording = None
    driver = None
    robot = None
    status = {"state": "PREPARING", "frames": 0}
    write(out / "status.json", status)
    try:
        need_cameras = args.record or verify_scene is not None
        robot = runtime.make_robot(c if need_cameras else dict(c, cameras={}), s, b)

        def match(v):
            try:
                require_home(b, v, dict(c, home_native=q[0]))
            except ValueError as exc:
                raise ValueError(
                    "Start differs from this track. Use supervised teleop to reach its start pose."
                ) from exc

        def connect_passive():
            if stopped():
                raise StopRequested("STOP before connection")
            runtime.connect(robot, armed=False, c=c, sink=sink, stop=stopped)
            if need_cameras:
                verify_optics(c, sink)
            start = time.perf_counter()
            obs = camera_observation(robot, c) if need_cameras else robot.get_observation()
            value = b.vector(obs)
            if verify_scene is not None:
                verify_scene(obs)
            print(
                "Measured:",
                np.round(value, 3),
                "difference from track start:",
                np.round(value - q[0], 3),
                flush=True,
            )
            sink.emit("initial", native=value, reference=q[0])
            command_gate(
                value,
                c["absolute_limits_native"],
                age=time.perf_counter() - start,
                max_age=c["max_action_age_s"],
                stopped=stopped(),
            )
            match(value)

        if not execute:
            connect_passive()
            status["state"] = "START_MATCH_NO_ACTION"
            print("Inside existing start tolerances. No torque change or motion command.")
            return
        if args.record:
            recording = Capture(out)

        def start_motion():
            connect_passive()

            if stopped():
                raise StopRequested("STOP before configuration")
            runtime.configure_hold(robot, c, sink, stopped, verify=match, boundary=b)
            write(out / "status.json", dict(state="RUNNING", target_frames=len(u)))

        driver = GuardedReplay(robot, b, c, q, u, sink, stopped, connect=start_motion, video=recording)
        run_official(driver, ds, offline=False)
        status["state"] = "REPLAY_COMPLETE"
    except BaseException as exc:
        status.update(
            state="STOPPED" if isinstance(exc, (StopRequested, KeyboardInterrupt)) else "ERROR",
            error=repr(exc),
        )
        raise
    finally:
        try:
            if robot is not None:
                runtime.cleanup(robot, execute, sink, hold_config=c)
        finally:
            signal.signal(signal.SIGTERM, old)
            sink.close()
            status["frames"] = 0 if driver is None else driver.index
            if getattr(robot, "_arming_failure", None):
                status["arming"] = robot._arming_failure
            if driver is not None:
                status["final_readback"] = driver.final_readback
            status.update(motion=status["state"], comparison="SKIPPED", video="SKIPPED", recording_requested=args.record)
            with (out / "telemetry.jsonl").open() as stream:
                failures = [row for row in map(json.loads, stream) if row["event"].endswith("_failed")]
            if failures:
                status.update(state="CLEANUP_FAILED", failures=failures)
                print(
                    "WARNING: check physical support and power. Cleanup failed.",
                    failures,
                    file=sys.stderr,
                )
            if status["state"] == "REPLAY_COMPLETE":
                status["state"] = "POSTPROCESSING"
            write(out / "status.json", status)
            errors = {}
            try:
                if driver is not None and driver.samples:
                    try:
                        compare(out, b, q, driver.samples)
                        status["comparison"] = "OK"
                    except Exception as exc:
                        errors["comparison"] = exc
                        status["comparison"] = "FAILED"
                    if recording is not None and not failures:
                        print("Encoding front/wrist after driver cleanup. Torque may still be on.", flush=True)
                        try:
                            recording.export(out, c, driver.samples, m["task"])
                            status["video"] = "OK"
                        except Exception as exc:
                            errors["video"] = exc
                            status["video"] = "FAILED"
                if errors:
                    stage = next(iter(errors))
                    status["postprocess_error"] = repr(errors[stage])
                    status["postprocess_errors"] = {name:repr(exc) for name,exc in errors.items()}
                    write(out / "postprocess_error.json",
                          dict(stage=stage, error=status["postprocess_error"], errors=status["postprocess_errors"]))
                    raise errors[stage]
                if status["state"] == "POSTPROCESSING":
                    status["state"] = "REPLAY_COMPLETE"
            except BaseException:
                if status["state"] == "POSTPROCESSING":
                    status["state"] = "POSTPROCESS_ERROR"
                raise
            finally:
                write(out / "status.json", status)
                print(status, flush=True)
                if recording is not None:
                    recording.close()
            if failures:
                raise RuntimeError("Driver cleanup failure. See status.json")
