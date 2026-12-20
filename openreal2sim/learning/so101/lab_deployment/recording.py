"""Validate completed single-episode LeRobot outputs, independent of control status."""

import json

from .core import read


def check_episode(folder, frames, *, replay=False):
    """Count decoded video, data rows and sequential telemetry after the writer closes."""
    import av
    import pyarrow.parquet as pq

    if type(frames) is not int or frames <= 0:
        raise ValueError(f"Invalid frame count {frames!r}")
    root = folder / "lerobot"
    counts = {}
    for role in ("front", "wrist"):
        path = root / "videos" / ("observation.images." + role)
        count = 0
        for file in sorted(path.rglob("*.mp4")):
            with av.open(str(file)) as video:
                count += sum(1 for _ in video.decode(video=0))
        if count != frames:
            raise ValueError(f"{role}: decoded {count}/{frames} frames")
        counts[role] = count
    info = read(root / "meta/info.json")
    if info.get("total_frames") != frames or info.get("total_episodes") != 1:
        raise ValueError("LeRobot metadata does not match the recorded episode")
    rows = 0
    for file in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(file, columns=["frame_index", "episode_index", "observation.state", "action"])
        n = len(table)
        if (table["frame_index"].to_pylist() != list(range(rows, rows+n))
                or table["episode_index"].to_pylist() != [0]*n
                or any(column.null_count for column in table.columns)):
            raise ValueError("Invalid LeRobot frame indices, state or actions")
        rows += n
    if rows != frames:
        raise ValueError(f"LeRobot data rows: {rows}/{frames}")
    key = "step" if replay else "frame_index"
    with (folder / "telemetry.jsonl").open() as stream:
        indices = [row[key] for row in map(json.loads, stream) if row.get("event") == "frame"]
    if indices != list(range(frames)):
        raise ValueError(f"Nonsequential or missing telemetry: {len(indices)}/{frames}")
    return dict(**counts, rows=rows, telemetry=len(indices))


def recording_issues(session):
    """Preserve partial data for diagnosis, but never attest to its completeness."""
    issues = {}
    for section in ("attempts", "replays"):
        replay = section == "replays"
        for folder in sorted((session / section).glob("*")):
            if not folder.is_dir():
                continue
            try:
                status = read(folder / "status.json")
                recorded = (folder / "lerobot").exists()
                if replay and not (recorded or status.get("recording_requested") or
                                   status.get("video") in ("OK", "FAILED")):
                    continue
                count = status.get("frames", 0)
                if count or recorded:
                    check_episode(folder, count, replay=replay)
                elif status.get("status") == "TIME_LIMIT_REACHED":
                    raise ValueError("No recorded frames")
                if status.get("recording_error") or status.get("video") == "FAILED":
                    raise ValueError(status.get("recording_error") or "Replay video export failed")
            except Exception as exc:
                issues[str(folder.relative_to(session))] = repr(exc)
    return issues
