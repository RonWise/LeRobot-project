"""Full-rate diagnostic RGB video alongside the independently sampled LeRobot rows."""
from contextlib import ExitStack, contextmanager
import queue
import threading
from unittest.mock import patch

from .day3_mplib import core


class _Stream:
    """One encoder per camera. Never delay the camera or command loop for video."""
    def __init__(self, path, config):
        self.path = path
        self.config = config
        self.frames = queue.Queue(maxsize=32)
        self.closed = threading.Event()
        self.stamps = []
        self.dropped = 0
        self.error = None
        self.worker = threading.Thread(target=self.encode, name=path.stem + "-archive", daemon=True)
        self.worker.start()

    def attach(self, camera):
        # LeRobot 0.4.4 publishes a new immutable RGB array and timestamp
        # immediately before signaling this event from the camera thread.
        event = camera.new_frame_event
        signal = event.set

        def notify():
            signal()
            if self.error is None and not self.closed.is_set():
                try:
                    self.frames.put_nowait((camera.latest_timestamp, camera.latest_frame))
                except queue.Full:
                    self.dropped += 1

        return patch.object(event, "set", notify)

    def encode(self):
        try:
            import av
            tmp = self.path.with_suffix(".partial.mkv")
            with av.open(str(tmp), "w") as video:
                stream = video.add_stream("libx264rgb", rate=int(self.config["fps"]))
                stream.width, stream.height = self.config["width"], self.config["height"]
                stream.pix_fmt = "rgb24"
                stream.thread_count = 2
                stream.options = {"preset": "ultrafast", "crf": "0", "tune": "zerolatency"}
                while not self.closed.is_set() or not self.frames.empty():
                    try:
                        stamp, rgb = self.frames.get(timeout=.1)
                    except queue.Empty:
                        continue
                    if rgb.shape != (stream.height, stream.width, 3):
                        raise ValueError(f"Unexpected camera shape {rgb.shape}")
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = len(self.stamps)
                    for packet in stream.encode(frame):
                        video.mux(packet)
                    self.stamps.append(stamp)
                if not self.stamps:
                    raise ValueError("No camera frames")
                for packet in stream.encode():
                    video.mux(packet)
            tmp.replace(self.path)
        except Exception as exc:
            self.error = repr(exc)

    def finish(self):
        self.closed.set()
        self.worker.join()
        return dict(video=self.path.name, fps=self.config["fps"], frames=len(self.stamps),
                    camera_receive_s=self.stamps, dropped=self.dropped, error=self.error)


@contextmanager
def archive(cameras, config, out):
    """Retain the native camera feeds without opening another USB handle."""
    streams = {}
    try:
        with ExitStack() as stack:
            for role, camera in cameras.items():
                streams[role] = _Stream(out / (role + ".mkv"), config["cameras"][role])
                stack.enter_context(streams[role].attach(camera))
            yield
    finally:
        report = {name: stream.finish() for name, stream in streams.items()}
        for name, info in report.items():
            if info["error"] or info["dropped"]:
                print("Неполное обзорное видео", name, "пропуски", info["dropped"], info["error"])
        core.write(out / "streams.json", report)
