"""Publish measured SO-101 episodes and their matching expert rollouts through the v3 writer."""
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from openreal2sim.learning.so101.contract import FPS
from openreal2sim.learning.so101.dataset_io.artifacts import CONTRACT, diagnostics_path
from openreal2sim.learning.so101.lab_deployment import core
from openreal2sim.learning.so101.training.data import file_inventory, verify_source_contract
from openreal2sim.learning.so101.training.evidence import validate_contract

SIM = Path("plan/group_000/episode_0000")
REAL = Path("measured")
ROLES = {"front": "base_camera", "wrist": "wrist_camera"}
S_CONTRACT = Path("configs/train/contract.json")


class Capture:
    """Preallocate the RGB spool before motion. No encoding or resampling on the control clock."""

    def __init__(self, path, config, count):
        self.path, self.count, self.index = path, count, 0
        self.shapes = {k: (v["height"], v["width"], 3) for k, v in config["cameras"].items()}
        if set(self.shapes) != set(ROLES) or config["fps"] != FPS or count <= 0:
            raise ValueError("Expected both cameras and 20 Hz")
        self.files = {}
        path.mkdir()
        size = (count + 1) * sum(int(np.prod(shape)) for shape in self.shapes.values())
        # Reserve space for the sampled RGB spool, full-rate camera videos
        # and both encodings of the sampled RGB observations.
        if shutil.disk_usage(path).free < 4 * size:
            raise OSError(f"Недостаточно места для камер и экспорта. Нужно около {4*size/1e9:.1f} ГБ")
        try:
            for role, shape in self.shapes.items():
                stream = self.files[role] = (path / (role + ".rgb")).open("xb")
                os.posix_fallocate(stream.fileno(), 0, (count + 1) * int(np.prod(shape)))
        except BaseException:
            self.close()
            raise

    def capture(self, obs):
        if self.index > self.count:
            raise ValueError("Unexpected extra frame")
        for role, stream in self.files.items():
            frame = obs[role]
            if frame.dtype != np.uint8 or frame.shape != self.shapes[role]:
                raise ValueError(f"Unexpected {role} RGB format")
            stream.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        self.index += 1

    def close(self):
        for stream in self.files.values():
            if not stream.closed:
                # A cancellation must not leave the preallocated tail on disk.
                stream.truncate(stream.tell())
                stream.close()

    def compress(self):
        from openreal2sim.learning.so101.dataset_io.streaming import _Encoder
        if self.index != self.count + 1:
            raise ValueError("Missing real frames")
        videos, shapes = {}, {}
        for role, camera in ROLES.items():
            shape = self.shapes[role]
            shapes[camera] = list(shape)
            videos[camera] = f"rgb/{camera}.mkv"
            encoder = _Encoder(self.path / videos[camera], shape, lossless=True)
            try:
                with (self.path / (role + ".rgb")).open("rb") as stream:
                    for _ in range(self.index):
                        encoder.append(np.fromfile(stream, np.uint8, count=np.prod(shape)).reshape(shape))
                encoder.finish()
                encoder.partial.replace(encoder.path)
            finally:
                encoder.abort()
        return dict(format="ffv1_rgb_lossless", fps=FPS, frames=self.index, shapes=shapes, videos=videos)


def actual_rows(log, b, expected):
    """Use the accepted driver commands and pre-write encoders. Keep receipt times separately."""
    with log.open() as stream:
        events = [json.loads(line) for line in stream]
    frames = [e for e in events if e["event"] == "frame"]
    pairs = [e for e in events if e["event"] == "camera_pair"]
    terminal, = [e for e in events if e["event"] == "terminal"]
    n = len(expected)
    if n < 1 or [e["step"] for e in frames] != list(range(n)) or (
            [e["step"] for e in pairs] != list(range(n + 1)) or terminal["step"] != n):
        raise ValueError("Partial or reordered replay")
    q = np.array([e["measured"] for e in frames + [terminal]], float)
    u = np.array([e["sent"] for e in frames], float)
    sent = np.array([e["send_s"] for e in frames])
    read = np.array([e["read_s"] for e in frames + [terminal]])
    cameras = np.array([[e["camera_receive_s"][k] for k in ROLES] for e in pairs])
    if (q.shape != (n+1, 6) or u.shape != (n, 6) or not np.isfinite(q).all() or not np.isfinite(u).all()
            or not np.isfinite(cameras).all() or not np.isfinite(sent).all()
            or not np.isfinite(read).all() or np.any(read[:-1] > sent) or np.any(sent >= read[1:])
            or np.any(np.diff(cameras, axis=0) < 0) or np.any(cameras[:-1] > sent[:, None])):
        raise ValueError("Invalid measured replay clock or pose")
    states = np.asarray(b.model(q), np.float32)
    actions = np.asarray(b.model(u), np.float32)
    np.testing.assert_allclose(actions, expected, atol=1e-6, rtol=0)
    return dict(native_measured_state=q[:-1], native_sent_action=u, terminal_native_state=q[-1],
                measured_state=states[:-1], next_measured_state=states[1:],
                terminal_measured_state=states[-1], commanded_action=actions, applied_action=actions,
                timestamp_s=np.arange(n+1) / FPS, wall_timestamp_s=read-read[0],
                read_s=read, send_s=sent, camera_receive_s=cameras)


def save_real(folder, capture, b, task):
    log = folder / REAL / "telemetry.jsonl"
    with np.load(folder / SIM / "trajectory.npz", allow_pickle=False) as raw:
        rows = actual_rows(log, b, raw["commanded_action"])
    np.savez_compressed(folder / REAL / "trajectory.npz", **rows)
    storage = capture.compress()
    intervals = np.diff(rows["send_s"])
    timing = dict(effective_hz=float(1 / intervals.mean()) if len(intervals) else None,
                  max_command_interval_ms=float(intervals.max()*1000) if len(intervals) else None,
                  max_skew_ms=float(np.abs(np.diff(rows["camera_receive_s"], axis=1)).max()*1000),
                  repeated_frames=dict(zip(ROLES, (np.diff(rows["camera_receive_s"], axis=0) == 0)
                                           .sum(axis=0).tolist())))
    core.write(folder / REAL / "metadata.json", dict(collection_kind="paired_robot",
               task_instruction=task, camera_shapes=storage["shapes"], camera_storage=storage,
               telemetry_sha256=core.digest(log), clock=timing, camera_order=list(ROLES)))
    print("Тайминг REAL", timing)
    return timing


def export(root, sources, domain, *, approved=False):
    from openreal2sim.learning.so101.dataset_io.worker import write_dataset
    # The physical stream was validated by the collector. Keep it separate from simulated outcomes.
    target = root / domain
    for src in sources:
        meta = core.read(src / "metadata.json")
        if (meta["collection_kind"] == "paired_robot") != (domain == "real"):
            raise ValueError("Dataset source domain mismatch")
        if domain == "real" and meta["telemetry_sha256"] != core.digest(src / "telemetry.jsonl"):
            raise ValueError("Changed telemetry")
    write_dataset(target, "local/so101_" + domain, sources, version="v3.0", export_workers=1)
    info = core.read(target / "meta/info.json")
    policy = core.read(S_CONTRACT)
    validate_contract(policy, info["features"], info["fps"])
    side = diagnostics_path(target) / CONTRACT
    evidence = core.read(side)
    if approved:
        evidence.update(status="OPERATOR_ACCEPTED_PAIR", review="See pairs.json in the parent directory")
    evidence.update(source_kind="paired_mplib_" + domain, dataset_inventory=file_inventory(target))
    core.write(side, evidence)
    verify_source_contract(target, policy, require=True)
    return core.digest(side)


def publish_real(folder, capture, b, task):
    timing = save_real(folder, capture, b, task)
    export(folder / "pair", [folder / REAL], "real")
    for role in ROLES:
        (folder / REAL / (role + ".rgb")).unlink()
    return timing


def appearance_proof(folder):
    visual = folder / "appearance"
    report = core.read(visual / "appearance.json")
    required = {"scene.yaml", "scene.json", "environment.glb", "table.glb", "blue_cube.glb", "red_plate.glb"}
    for obj in ("blue_cube", "red_plate"):
        if report["surfaces"][obj]["source"] != "front":
            raise ValueError(f"Недостаточно видна поверхность {obj}. Проверьте снимок перед сбором.")
    if not required.issubset(report["hashes"]) or core.digest(folder / "scene.yaml") != report["hashes"]["scene.yaml"]:
        raise ValueError("Planner scene differs from reconstructed scene")
    for name, digest in report["hashes"].items():
        if core.digest(visual / name) != digest:
            raise ValueError(f"Reconstruction changed: {name}")
    return dict(sha256=core.digest(visual / "appearance.json"),
                **{k:report[k] for k in ("inputs", "surfaces", "table_approx_fraction", "background_approx_fraction")})


def inventory(folder):
    """Bind the matching commands, raw data, calibration and timing to the accepted pair."""
    if core.read(folder / "source.json").get("appearance") != appearance_proof(folder):
        raise ValueError("Reconstruction does not match the recorded pair")
    paths = [folder / x for x in ("scene.yaml", "appearance/appearance.json", "measured/status.json", "objects.json", "camera.json", "day03.json", "physical_start.json",
                                 "pick.json", "source.json", "measured/telemetry.jsonl")]
    # The diagnostic 30 FPS feeds are independent of the training rows.
    if (folder / "recording_config.json").is_file():
        paths.append(folder / "recording_config.json")
    for domain, raw in (("sim", SIM), ("real", REAL)):
        paths.append(diagnostics_path(folder / "pair" / domain) / CONTRACT)
        paths.extend(folder / raw / x for x in ("metadata.json", "trajectory.npz",
                                                "rgb/base_camera.mkv", "rgb/wrist_camera.mkv"))
    if core.read(folder / "day03.json")["recovery"]:
        paths.append(folder / SIM.parent / "recovery.json")
    return {str(path.relative_to(folder)): core.digest(path) for path in paths}


def completed_before_timeout(report, status, frames):
    # Earlier sessions saved a stopped review copy. New sessions distinguish
    # a completed replay from a failed trim and offer review immediately.
    home = status.get("home", {})
    stopped = (status.get("state") == "STOPPED" and status.get("review_only") is True
               and status.get("error") == report.get("home_error"))
    recorded = (status.get("state") == "REPLAY_COMPLETE" and home.get("state") == "UNCONFIRMED"
                and home.get("error") == report.get("home_error"))
    return (report.get("mode") == "live" and report.get("simulation_success") is True
            and (recorded or stopped)
            and report.get("replay_status") == "CLI_COMPLETED"
            and report.get("home_status") == "UNCONFIRMED"
            and str(report.get("home_error")).startswith("HomeSettleTimeout(")
            and not status.get("export_error") and frames > 0 and report["frames"] == frames
            and status.get("captured_observations") == frames + 1)


def accept_finished(folder, kind="all", base=Path("outputs")):
    """Record an explicit, offline operator verdict without rewriting robot logs."""
    folder = Path(folder).resolve()
    if folder.parent != base.resolve() or not folder.name.startswith("collect_live_"):
        raise ValueError("Укажите один каталог outputs/collect_live_…")
    target = folder / "pair/decision.json"
    if target.exists():
        raise ValueError("Решение по этой записи уже сохранено")
    report = core.read(folder / "pick.json")
    status = core.read(folder / REAL / "status.json")
    source = core.read(folder / "source.json")
    n = report["frames"]
    if (kind not in ("all", source["kind"]) or report.get("physical_success") is not None
            or not completed_before_timeout(report, status, n)):
        raise ValueError("Нужен завершённый трек с таймаутом только при финальной доводке HOME")
    for domain in ("real", "sim"):
        dataset = folder / "pair" / domain
        verify_source_contract(dataset, core.read(S_CONTRACT), require=True)
        if core.read(dataset / "meta/info.json")["total_frames"] != n:
            raise ValueError("Неполная запись " + domain)
    decision = dict(accepted=True, id=folder.name, frames=n, review="operator_after_home_timeout",
                    physical_success=True, inventory=inventory(folder))
    with target.open("x") as stream:
        json.dump(decision, stream, indent=2)
    print("Оператор подтвердил перенос. HOME остаётся неподтверждённой.", folder.name)


def approved_transfer(decision, report, status):
    timeout = completed_before_timeout(report, status, decision["frames"])
    if decision.get("review") == "operator_after_home_timeout":
        return (timeout and report.get("physical_success") is None
                and decision.get("physical_success") is True)
    return (report["physical_success"] is True and
            (status["state"] == "COMPLETE" or (status["state"] == "REPLAY_COMPLETE" and timeout)))


def aggregate(out, kind="all", base=Path("outputs")):
    folders, episodes = [], []
    for path in sorted(base.glob("collect_live_*/pair/decision.json")):
        decision = core.read(path)
        if decision["accepted"] is not True:
            continue
        folder = path.parents[1]
        source = core.read(folder / "source.json")
        if kind != "all" and source["kind"] != kind:
            continue
        report = core.read(folder / "pick.json")
        status = core.read(folder / REAL / "status.json")
        if decision["inventory"] != inventory(folder) or decision["id"] != folder.name:
            raise ValueError(f"Changed pair {folder}")
        approved = approved_transfer(decision, report, status)
        for domain in ("sim", "real"):
            verify_source_contract(folder / "pair" / domain, core.read(S_CONTRACT), require=True)
        with np.load(folder / SIM / "trajectory.npz") as sim, np.load(folder / REAL / "trajectory.npz") as real:
            real_actions = real["commanded_action"]
            np.testing.assert_allclose(real_actions, sim["commanded_action"], atol=1e-6, rtol=0)
        if (not approved or len(real_actions) != decision["frames"] or source["kind"] not in ("planner", "correction")
                or (source["kind"] == "correction") != (source["parent"] is not None)):
            raise ValueError(f"Incomplete pair {folder}")
        episodes.append(dict(episode_index=len(folders), id=folder.name, source=source,
                             home_status=report.get("home_status"), review=decision.get("review", "live"),
                             clock=core.read(folder / REAL / "metadata.json")["clock"],
                             decision_sha256=core.digest(path), frames=decision["frames"]))
        folders.append(folder)
    if not folders:
        raise ValueError("Нет принятых пар для экспорта")
    # Publish both only after both full round trips. Never append to an existing dataset.
    if out.exists():
        raise FileExistsError(out)
    stage = out.with_name(out.name + ".incomplete-" + str(time.time_ns()))
    stage.mkdir(parents=True)
    hashes = {key: export(stage, [f / raw for f in folders], key, approved=True)
              for key, raw in (("sim", SIM), ("real", REAL))}
    core.write(stage / "pairs.json", dict(episodes=episodes, contracts=hashes))
    stage.rename(out)
    print("Экспорт", out, "пар", len(folders))


def accepted_real(folder, kind, expected_sha, session):
    path = folder / "pair/decision.json"
    d = core.read(path)
    if core.digest(path) != expected_sha or d["accepted"] is not True or d["id"] != folder.name:
        raise ValueError(f"Unverified operator decision: {folder}")
    source = core.read(folder / "source.json")
    parent = source.get("parent")
    if (source["kind"] != kind or source["session"] != session
            or (parent is not None) != (kind == "correction")):
        raise ValueError(f"Unexpected source kind or session: {folder}")
    report = core.read(folder / "pick.json")
    status = core.read(folder / "measured/status.json")
    if not approved_transfer(d, report, status):
        raise ValueError(f"Unconfirmed physical transfer: {folder}")
    # Reuse the hash-bound planner export. Only the corrections are encoded from raw video.
    required = ["source.json", "pick.json", "measured/status.json", "measured/trajectory.npz"]
    if kind == "correction":
        required += ["measured/metadata.json", "measured/telemetry.jsonl",
                     "measured/rgb/base_camera.mkv", "measured/rgb/wrist_camera.mkv"]
    for name in required:
        if name not in d["inventory"] or core.digest(folder / name) != d["inventory"][name]:
            raise ValueError(f"REAL inventory mismatch: {folder}/{name}")
    return dict(id=folder.name, frames=d["frames"], kind=kind, parent=parent,
                decision_sha256=expected_sha, home_status=report["home_status"],
                profile=source["profile"], raw=str(folder / "measured"))


def verify_real_order(entries, raw):
    actual = [(r["episode_index"], r["frames"], Path(r["raw_source"]).parts[-2:]) for r in raw]
    expected = [(i, e["frames"], (e["id"], "measured")) for i, e in enumerate(entries)]
    if not entries or actual != expected:
        raise ValueError("Unexpected REAL episode order or source")


def verify_real(root, entries, contract_sha):
    import pyarrow.parquet as pq
    side = diagnostics_path(root / "real") / CONTRACT
    info = core.read(root / "real/meta/info.json")
    if (core.digest(side) != contract_sha or info["robot_type"] != "so101_follower"
            or info["total_episodes"] != len(entries) or info["codebase_version"] != "v3.0"):
        raise ValueError("Expected the accepted SO-101 REAL export")
    verify_real_order(entries, core.read(side)["episodes"])
    policy = core.read(S_CONTRACT)
    validate_contract(policy, info["features"], info["fps"])
    proof = verify_source_contract(root / "real", policy, require=True)
    if not proof["dataset_hash_bound"]:
        raise ValueError("Missing video inventory")
    table = pq.read_table(root / "real/data", columns=["episode_index", "frame_index", "action", "observation.state"])
    if table.num_rows != sum(e["frames"] for e in entries) or table.num_rows != info["total_frames"]:
        raise ValueError("Unexpected REAL frame count")
    for i, e in enumerate(entries):
        rows = table.take(np.flatnonzero(table["episode_index"].to_numpy() == i))
        np.testing.assert_array_equal(rows["frame_index"].to_numpy(), np.arange(e["frames"]))
        with np.load(Path(e["raw"]) / "trajectory.npz", allow_pickle=False) as raw:
            for column, field in [("action", "commanded_action"), ("observation.state", "measured_state")]:
                values = np.asarray(rows[column].to_pylist(), dtype=np.float32)
                if values.shape != (e["frames"], 6) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid REAL {column}")
                np.testing.assert_array_equal(values, raw[field].astype(np.float32))
    print(root.name, len(entries), table.num_rows, "REAL rows verified", flush=True)
    return dict(episodes=[dict(e, episode_index=i) for i, e in enumerate(entries)], contracts={"real": contract_sha})


def export_real_groups(out, manifest_path):
    """Reuse an approved planner export and encode only measured post-takeover demonstrations."""
    manifest = core.read(manifest_path)
    session = manifest["session"]
    archive = Path(manifest["planner_manifest"])
    if core.digest(archive) != manifest["planner_sha256"]:
        raise ValueError("Planner manifest changed")
    if out.exists():
        raise FileExistsError(out)
    existing = core.read(archive)
    plans = [accepted_real(archive.parent.parent / e["id"], "planner", e["decision_sha256"], session)
             for e in existing["episodes"]]
    corrections = [accepted_real(archive.parent.parent / name, "correction", sha, session)
                   for name, sha in manifest["correction_decisions"].items()]
    if (not plans or not corrections or len({e["id"] for e in plans + corrections}) != len(plans) + len(corrections)
            or len({e["parent"]["attempt"] for e in corrections}) != len(corrections)):
        raise ValueError("Missing or repeated REAL demonstration")
    stage = out.with_name(out.name + ".incomplete-" + str(time.time_ns()))
    stage.mkdir(parents=True)
    for name in ("real", "real.diagnostics"):
        shutil.copytree(archive.parent / name, stage / "planner" / name)
    planner = stage / "planner"
    core.write(planner / "pairs.json", verify_real(planner, plans, existing["contracts"]["real"]))
    correction = stage / "dagger"
    correction.mkdir()
    sha = export(correction, [Path(e["raw"]) for e in corrections], "real", approved=True)
    core.write(correction / "pairs.json", verify_real(correction, corrections, sha))
    stage.rename(out)
    print("REAL datasets:", out)
