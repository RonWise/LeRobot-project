"""Join the two physical parts of one DAgger intervention for review. No device I/O."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAME = "S_DAgger.mkv"
CLOCK = Fraction(1, 1000)
WIDTH, HEIGHT = 1688, 640
COLUMNS = (("front", 0, 960), ("wrist", 968, 720))
COLORS = ("#56dfc2", "#ffba68")
DARK = "#101923"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _parts(folder, session):
    source = _read(folder / "source.json")
    if source["kind"] != "correction" or not source.get("parent"):
        raise ValueError("Нужна запись подхвата MPlib после S")
    parent = source["parent"]
    name = parent["attempt"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Некорректное имя попытки S")
    session = session or folder.parent / "lab" / source["session"]
    attempt = session / "attempts" / name
    # The S MP4 uses a nominal 20 Hz clock, even across slow policy queries.
    # Both views for each step must be held until the next observation.
    with (attempt / "telemetry.jsonl").open() as stream:
        rows = [r for r in map(json.loads, stream) if r["event"] == "frame"]
    if not rows or [r["frame_index"] for r in rows] != list(range(parent["frames"])):
        raise ValueError("Неполная телеметрия S")
    start = rows[0]["read_start_s"]
    times = [r["read_start_s"] - start for r in rows]
    times.append(_read(attempt / "status.json")["control_wall_s"])
    with np.load(folder / "measured/trajectory.npz", allow_pickle=False) as archive:
        reads = archive["read_s"]
    # The last read is the terminal observation, after the last REAL row.
    return ((attempt / "lerobot", np.asarray(times)),
            (folder / "pair/real", reads - reads[0]))


def _pairs(root, count):
    with ExitStack() as stack:
        views = []
        for role, _, _ in COLUMNS:
            directory = root / "videos" / ("observation.images." + role)
            paths = list(directory.glob("chunk-*/file-*.mp4"))
            if len(paths) != 1:
                raise ValueError(f"Ожидался один MP4 на эпизод в {directory}, найдено {len(paths)}")
            path = paths[0]
            video = stack.enter_context(av.open(str(path)))
            video.streams.video[0].thread_count = 1
            views.append(video.decode(video=0))
        for _, front, wrist in zip(range(count), *views, strict=True):
            yield front, wrist


def _font(name, size):
    try:
        return ImageFont.truetype(name + ".ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _clock(ms):
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms // 100 % 10}"


def _layout(stage, duration):
    banner = Image.new("RGB", (WIDTH, 64), DARK)
    draw = ImageDraw.Draw(banner)
    bold = _font("DejaVuSans-Bold", 22)
    draw.text((22, 30), "SO-101", font=bold, anchor="lm", fill="white")
    draw.text((132, 30), "REAL", font=bold, anchor="lm", fill="#9eb3c7")
    for idx, (x, label) in enumerate(((528, "01    SmolVLA · S"), (816, "02    DAgger · MPlib"))):
        if idx == stage:
            draw.rounded_rectangle((x, 9, x + 268, 51), radius=9, fill=COLORS[idx])
        draw.text((x+134, 30), label, font=bold, anchor="mm",
                  fill=DARK if idx == stage else "#a5b7c9")
    mono = _font("DejaVuSansMono", 21)
    draw.text((WIDTH-22, 30), "/ " + _clock(duration), anchor="rm", font=mono, fill="#a5b7c9")
    footer = Image.new("RGB", (WIDTH, 36), DARK)
    for role, x, width in COLUMNS:
        ImageDraw.Draw(footer).text((x+width//2, 18), role.upper(), anchor="mm",
                                    font=_font("DejaVuSans-Bold", 17), fill="#c6d6e5")
    return banner, mono, np.asarray(footer)


def _compose(canvas, banner, mono, pair, now, split, end):
    head = banner.copy()
    draw = ImageDraw.Draw(head)
    draw.text((WIDTH-158, 30), _clock(now), anchor="rm", font=mono, fill="white")
    draw.rectangle((0, 60, WIDTH, 63), fill="#344352")
    for color, left, right in zip(COLORS, (0, split), (split, end)):
        if now > left:
            draw.rectangle((WIDTH*left//end, 60, WIDTH*min(now, right)//end, 63), fill=color)
    canvas[:64] = np.asarray(head)
    for frame, (_, x, width) in zip(pair, COLUMNS, strict=True):
        scale = min(width/frame.width, 540/frame.height)
        w, h = round(frame.width*scale), round(frame.height*scale)
        y = 64 + (540-h)//2
        x += (width-w)//2
        canvas[y:y+h, x:x+w] = frame.to_ndarray(format="rgb24", width=w, height=h)
    return av.VideoFrame.from_ndarray(canvas, format="rgb24")


def render(folder, session=None):
    """Stream matched front/wrist rows into a separate, atomically published MKV."""
    parts = _parts(folder, session)
    times = [np.rint(t * 1000).astype(np.int64) for _, t in parts]
    if any(len(t) < 2 or t[0] != 0 or np.any(np.diff(t) <= 0) for t in times):
        raise ValueError("Некорректное время наблюдений")
    split = int(times[0][-1])
    times[1] += split
    end = int(times[1][-1])
    target = folder / NAME
    canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".dagger-", suffix=".mkv", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with av.open(str(partial), "w") as video:
            stream = video.add_stream("libvpx-vp9", rate=20)
            stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
            stream.codec_context.time_base = CLOCK
            stream.codec_context.thread_count = 3
            stream.bit_rate = 0
            stream.options = {"deadline": "realtime", "cpu-used": "6", "row-mt": "1",
                              "tile-columns": "1", "lag-in-frames": "0", "crf": "27"}
            for stage, ((root, _), stamps) in enumerate(zip(parts, times, strict=True)):
                banner, mono, footer = _layout(stage, end)
                canvas[:] = footer[0, 0]
                canvas[-36:] = footer
                for pts, pair in zip(stamps[:-1], _pairs(root, len(stamps)-1), strict=True):
                    frame = _compose(canvas, banner, mono, pair, int(pts), split, end)
                    frame.pts, frame.time_base = int(pts), CLOCK
                    if pts == stamps[0]:
                        frame.pict_type = av.video.frame.PictureType.I
                    for packet in stream.encode(frame):
                        video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path, help="outputs/collect_live_...")
    parser.add_argument("--session", type=Path, help="Session containing the original S attempt")
    args = parser.parse_args()
    os.nice(10)
    print("S + DAgger ·", render(args.folder, args.session))


if __name__ == "__main__":
    main()
