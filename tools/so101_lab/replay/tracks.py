"""Prepare a single HF episode in follower units. No motor or camera I/O."""

from pathlib import Path
import hashlib
import json
import re
import tempfile

import numpy as np

from openreal2sim.learning.so101.contract import JOINTS, FPS
from openreal2sim.learning.so101.lab_deployment.core import (
    command_gate,
    digest,
    read,
    require_home,
    write,
)


def names():
    return [k + ".pos" for k in JOINTS]


def check_clock(ts, n):
    if n < 1 or ts.shape != (n,) or not np.allclose(ts, np.arange(n) / FPS, atol=1e-4, rtol=0):
        raise ValueError("Expected contiguous 20 Hz timestamps")


def from_sim(raw, boundary):
    import yaml

    config = yaml.safe_load(str(raw["embedded_runtime_config_yaml"]))
    (key,) = config["keys"]
    sim = config["local"][key]["simulation"]
    if (
        sim.get("robot_uids") != "so101_openr2s"
        or sim.get("control_mode") != "pd_joint_pos"
        or sim.get("sim_config", {}).get("control_freq") != FPS
    ):
        raise ValueError("Expected a SO-101 pd_joint_pos trajectory at 20 Hz")
    q, u = raw["measured_state"], raw["applied_action"]
    check_clock(raw["timestamp_s"], len(u) + 1)
    if q.shape != u.shape or u.shape != (len(u), 6):
        raise ValueError("Expected matching T x 6 state and applied_action")
    return boundary.native(q), boundary.native(u)


def arrays(ds):
    if ds.fps != FPS:
        raise ValueError("Only 20 Hz SO-101 episodes are supported")
    for key in ["observation.state", "action"]:
        if ds.features[key]["names"] != names():
            raise ValueError(f"{key} must have six SO-101 native .pos names in training order")
    rows = ds.hf_dataset.select_columns(
        ["frame_index", "episode_index", "timestamp", "observation.state", "action"]
    ).with_format("numpy")[:]
    n = len(rows["frame_index"])
    if not np.array_equal(rows["frame_index"], np.arange(n)):
        raise ValueError("Missing or repeated frames")
    if len(np.unique(rows["episode_index"])) != 1:
        raise ValueError("Expected one episode")
    check_clock(rows["timestamp"], n)
    return rows["observation.state"].astype(np.float64), rows["action"].astype(np.float64)


def validate(boundary, c, q, u):
    if not len(u) or u.shape != q.shape or u.shape != (len(u), 6):
        raise ValueError("Empty or inconsistent track")
    if not np.isfinite(q).all():
        raise ValueError("Invalid source state")
    for i, row in enumerate(u):
        try:
            command_gate(
                row, c["absolute_limits_native"], age=0, max_age=c["max_action_age_s"], stopped=False
            )
        except ValueError as exc:
            bounds = np.asarray(c["absolute_limits_native"])
            bad = ~np.isfinite(row) | (row < bounds[:, 0]) | (row > bounds[:, 1])
            raise ValueError(
                f"Rejected action {i}: {dict(zip(np.array(JOINTS)[bad], row[bad]))}"
            ) from exc
    command_gate(q[0], c["absolute_limits_native"], age=0, max_age=c["max_action_age_s"], stopped=False)
    try:
        require_home(boundary, u[0], dict(c, home_native=q[0]))
    except ValueError as exc:
        raise ValueError(f"First target differs from recorded start pose (deg, gripper %): {u[0] - q[0]}") from exc


def fingerprint(q, u):
    return hashlib.sha256(np.stack([q, u]).astype("<f4").tobytes()).hexdigest()


def from_attempt(attempt, boundary, q, u):
    if (
        attempt.get("teleop") is not True
        or attempt.get("dry_run") is not False
        or attempt.get("profile_id") != boundary.mapping.profile_id
    ):
        raise ValueError("Only recorded teleop with the active coordinate profile is supported")
    return boundary.native(q), boundary.native(u)


def prepare(dest, source, kind, b, c, *, start=0, count=None, episode=0, saturate=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dest, source = Path(dest), Path(source)
    if dest.exists():
        raise FileExistsError(dest)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", dest.name):
        raise ValueError("Invalid track name")
    if episode < 0:
        raise ValueError("Expected a non-negative episode number")
    if kind == "sim":
        if episode != 0:
            raise ValueError("NPZ contains exactly one trajectory")
        metadata = source.with_name("metadata.json")
        if metadata.is_file():
            meta = read(metadata)
            if meta.get("collection_kind") == "dagger_expert":
                raise ValueError("An expert continuation requires the original simulation state")
            if meta.get("schema") != "so101_raw_v2" or not meta.get("units", "").startswith(
                "absolute radians"
            ):
                raise ValueError("Expected project SO101 absolute radian actions")
        with np.load(source, allow_pickle=False) as raw:
            q, u = from_sim(raw, b)
            req = json.loads(str(raw["embedded_runtime_request_json"]))
            task = req["dense_episode_instruction"]
            if metadata.is_file() and meta["action_count"] != len(u):
                raise ValueError("Unexpected action count for source metadata")
        origin = {
            "file": str(source),
            "sha256": digest(source),
            "column": "applied_action",
        }
    elif kind in ("lerobot", "teleop"):
        from openreal2sim.learning.so101.dataset_io.worker import read_episode
        from openreal2sim.learning.so101.dataset_io.artifacts import load_contract

        contract = load_contract(source)
        conversion = contract.get("conversion", {})
        if conversion and conversion.get("profile_id") != b.mapping.profile_id:
            raise ValueError("Dataset coordinate profile differs from this follower")
        robot_type = read(source / "meta/info.json")["robot_type"]
        if saturate and (kind != "lerobot" or robot_type != "so101_sim_provisional"):
            raise ValueError("Gripper saturation is only for simulation recordings")
        attempt = source.parent / "attempt.json"
        units = "auto"
        if kind == "teleop":
            if contract.get("units") == "absolute_urdf_radians":
                raise ValueError("Converted dataset in radians: use --kind lerobot")
            if robot_type not in ("so_follower", "so101_follower"):
                raise ValueError("Expected a SO-101 follower recording")
            units = "radians" if attempt.is_file() else "hardware_degrees_percent"

        # Reuse the v2.1/v3.0 reader, including joint order, time and episode checks.
        # The physical follower consumes all recorded targets, including the final one.
        profile = Path(__file__).resolve().parents[3] / "configs/robot/profile.json"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "episode.npz"
            meta = read_episode(source, episode, units, output=path, profile=profile)
            with np.load(path, allow_pickle=False) as raw:
                if raw.get("requires_continuation_state", False):
                    raise ValueError("An expert continuation requires the original simulation state")
                q, u = raw["raw_state"], raw["raw_action"]
        if kind == "lerobot":
            q, u = b.native(q), b.native(u)
        elif units == "radians":
            q, u = from_attempt(read(attempt), b, q, u)
        elif meta["coordinate_profile_id"] != b.mapping.profile_id:
            raise ValueError("Teleop profile differs from this follower")
        task = meta["task"]
        origin = {
            "file": str(source), "episode": episode, "column": "action",
            "sha256": meta["data_sha256"], "format": meta["format"],
            "units": "absolute_urdf_radians" if meta["units"] == "radians" else meta["units"],
        }
    else:
        raise ValueError("Select sim, lerobot or teleop explicitly")
    n = len(u)
    end = n if count is None else start + count
    if not 0 <= start < end <= n:
        raise ValueError(f"Requested interval outside [0,{n})")
    q, u = q[start:end].astype(np.float32), u[start:end].astype(np.float32)
    raw_grip = u[:, 5].copy()
    if saturate:
        # Match the laptop RANGE_0_100 adapter only for the simulated gripper.
        # All six targets must still pass the measured bounds of this session.
        if not np.isfinite(raw_grip).all():
            raise ValueError("Nonfinite gripper target")
        u[:, 5] = np.clip(raw_grip, 0, 100)
    validate(b, c, q, u)
    repo_id = "local/" + dest.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "track"
        features = {
            k: dict(dtype="float32", shape=(6,), names=names()) for k in ("action", "observation.state")
        }
        ds = LeRobotDataset.create(
            repo_id=repo_id,
            root=stage / "dataset",
            fps=FPS,
            robot_type="so_follower",
            features=features,
            use_videos=False,
        )
        try:
            for state, action in zip(q, u, strict=True):
                ds.add_frame({"observation.state": state.copy(), "action": action.copy(), "task": task})
            ds.save_episode()
        finally:
            ds.finalize()
        q2, u2 = arrays(LeRobotDataset(repo_id, root=stage / "dataset", episodes=[0]))
        if fingerprint(q, u) != fingerprint(q2, u2):
            raise ValueError("HF numeric roundtrip mismatch")
        if saturate:
            np.save(stage / "original_gripper_percent.npy", raw_grip)
        manifest = dict(
            repo_id=repo_id,
            source=origin,
            kind=kind,
            profile_id=b.mapping.profile_id,
            start=start,
            frames=len(q),
            source_frames=n,
            fps=FPS,
            task=task,
            gripper_saturated=int(np.sum(u[:, 5] != raw_grip)),
            digest=fingerprint(q, u),
            max_step=np.abs(np.diff(np.vstack((q[0], u)), axis=0)).max(0).tolist(),
            initial_state=q[0].tolist(),
        )
        write(stage / "track.json", manifest)
        stage.rename(dest)
    return manifest


def load_track(path, b, c):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    m = read(path / "track.json")
    if m["profile_id"] != b.mapping.profile_id or m["fps"] != FPS:
        raise ValueError("Coordinate profile or control frequency changed")
    ds = LeRobotDataset(m["repo_id"], root=path / "dataset", episodes=[0])
    q, u = arrays(ds)
    if len(q) != m["frames"] or fingerprint(q, u) != m["digest"]:
        raise ValueError("Track changed since conversion")
    validate(b, c, q, u)
    return m, ds, q, u
