"""Bounded RGB capture and lazy lossless raw episodes; no LeRobot dependency.

Numeric trajectories stay in NPZ. Native RGB is streamed into lossless MKV sidecars;
only the human review MP4 is resized/lossy. Each writer owns a bounded queue,
and backpressure blocks the producer instead of dropping observations.
"""
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading

import numpy as np
from PIL import Image, ImageOps

from ..contract import CAMERAS, FPS
from .video_acceleration import ffmpeg_binary, select_h264_encoder, video_mode
from .video_queue import VideoEncodingQueue, nvenc_sessions


LOSSLESS_FORMATS = {'ffv1': 'ffv1_rgb_lossless', 'libx264rgb': 'h264_rgb_lossless'}
X264_RGB_ARGS = ['-c:v', 'libx264rgb', '-preset', 'ultrafast', '-qp', '0',
                 '-tune', 'zerolatency', '-pix_fmt', 'rgb24', '-f', 'matroska']


@lru_cache(maxsize=4)
def _has_x264rgb(binary):
    """Verify the installed FFmpeg preserves every channel before recording."""
    pixels = bytes(range(256)) * 24  # Two 32x32 RGB frames.
    cmd = [binary, '-nostdin', '-loglevel', 'error', '-filter_threads', '1', '-threads', '1']
    try:
        encoded = subprocess.run(
            [*cmd, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', '32x32', '-r', str(FPS),
             '-i', 'pipe:0', *X264_RGB_ARGS, '-threads', '1', 'pipe:1'],
            input=pixels, capture_output=True, check=True, timeout=5)
        decoded = subprocess.run(
            [*cmd, '-i', 'pipe:0', '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
             '-threads', '1', 'pipe:1'],
            input=encoded.stdout, capture_output=True, check=True, timeout=5)
        return decoded.stdout == pixels
    except (OSError, subprocess.SubprocessError):
        return False


def raw_rgb_codec():
    mode = os.environ.get('SO101_RAW_RGB_CODEC', 'auto')
    if mode == 'ffv1':
        return mode
    if mode not in ('auto', 'libx264rgb'):
        raise ValueError('SO101_RAW_RGB_CODEC must be auto, libx264rgb or ffv1')
    if _has_x264rgb(ffmpeg_binary()):
        return 'libx264rgb'
    if mode == 'libx264rgb':
        raise ValueError('libx264rgb failed the lossless RGB roundtrip check')
    return 'ffv1'


def _has_h264_decoder(binary):
    # Some distributions ship only OpenH264, which cannot read lossless RGB.
    try:
        listing = subprocess.check_output([binary, '-hide_banner', '-decoders'],
                                          stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.split()[1:2] == [b'h264'] for line in listing.splitlines())


@lru_cache(maxsize=4)
def _rgb_decoder(binary):
    if _has_h264_decoder(binary):
        return binary
    try:
        import imageio_ffmpeg
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        bundled = None
    if bundled and _has_h264_decoder(bundled):
        return bundled
    raise RuntimeError('Lossless RGB requires the native FFmpeg h264 decoder. '
                       'Install a full FFmpeg build or imageio-ffmpeg.')


class _Encoder:
    # Check initialization within a bounded number of submitted frames.
    STARTUP_FRAMES = 8
    STARTUP_TIMEOUT_S = 15

    def __init__(self, path, shape, *, lossless, codec=None, fps=FPS, output_params=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_name(self.path.name + '.partial')
        self.shape = shape
        self.fps = fps
        self.output_params = list(output_params or [])
        self.lossless = lossless
        if lossless:
            self.codec = codec or 'ffv1'
            if self.codec not in LOSSLESS_FORMATS:
                raise ValueError(f'Unsupported lossless RGB codec: {self.codec}')
        else:
            self.codec = codec or select_h264_encoder([shape],backend='ffmpeg')
        self.startup_frames = 0
        self.confirmed = False
        self.closed = False
        self._start()

    def _start(self):
        self.log = tempfile.TemporaryFile()
        self.log_lock = threading.Lock()
        self.progress = dict(ready=False)
        self.progress_event = threading.Event()
        self.progress_thread = None
        h, w, _ = self.shape
        options = (['-preset', 'fast', '-cq', '20', '-rc', 'vbr', '-b:v', '0'] if self.codec=='h264_nvenc' else
                   ['-preset', 'veryfast', '-crf', '20'])
        if self.lossless:
            codec = X264_RGB_ARGS if self.codec == 'libx264rgb' else [
                '-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'bgr0', '-f', 'matroska']
        else:
            codec = ['-c:v', self.codec, *options, '-pix_fmt', 'yuv420p',
                     '-movflags', '+faststart', '-f', 'mp4']
        gpu = self.codec == 'h264_nvenc'
        cmd = [ffmpeg_binary(), '-hide_banner', '-loglevel', 'verbose' if gpu else 'error', '-nostats', '-nostdin', '-y',
               '-filter_threads', '1', '-threads', '1', '-probesize', '32',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s:v', f'{w}x{h}', '-r', str(self.fps), '-i', 'pipe:0', '-an', *codec, *self.output_params,
               '-threads', '1', str(self.partial)]
        try:
            self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE if gpu else self.log)
        except BaseException:
            self.log.close()
            raise
        if gpu:
            # FFmpeg prints this output stream header only after opening the
            # encoder. Unlike periodic progress, it does not need more input
            # frames to arrive after the reporting interval (old FFmpeg builds).
            process, state, event = self.process, self.progress, self.progress_event
            def monitor():
                output_header = False
                try:
                    for line in process.stderr:
                        with self.log_lock:
                            self.log.seek(0, os.SEEK_END)
                            self.log.write(line)
                        if line.startswith(b'Output #0,'):
                            output_header = True
                        if output_header and ((b'Video:' in line and b'(h264_nvenc)' in line) or
                                              (line.strip().startswith(b'encoder') and line.rstrip().endswith(b'h264_nvenc'))):
                            state['ready'] = True
                            event.set()
                finally:
                    event.set()  # EOF also wakes startup failure handling.
            self.progress_thread = threading.Thread(target=monitor, daemon=True)
            self.progress_thread.start()

    def error(self):
        with self.log_lock:
            self.log.seek(0)
            return self.log.read().decode(errors='replace')[-4000:]

    def _stop(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        try:
            self.process.stdin.close()
        except (OSError, ValueError):
            pass
        self._join_progress()

    def _join_progress(self):
        if self.progress_thread is not None:
            self.progress_thread.join(timeout=5)
            if self.progress_thread.is_alive():
                raise RuntimeError(f'Video startup reader did not stop: {self.path}')
            self.process.stderr.close()
            self.progress_thread = None

    def _confirm(self):
        if self.codec == 'h264_nvenc' and not self.confirmed and self.progress['ready']:
            self.confirmed = True
            print(f'[Video] {self.path}: h264_nvenc (GPU), initialization confirmed', flush=True)

    def _recover_startup(self, fallback_reason):
        self._stop()
        reason = self.error().strip() or fallback_reason
        self.path.with_suffix('.nvenc_error.log').write_text(reason+'\n')
        raise RuntimeError(f'Video encoder failed; CPU fallback disabled: {self.path}: {reason}')

    def append(self, frame):
        startup = self.codec == 'h264_nvenc' and not self.confirmed
        if startup:
            self.startup_frames += 1
        try:
            self.process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast('B'))
            if startup:
                self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            if startup:
                self._recover_startup(str(exc))
                return
            raise RuntimeError(f'Video encoder failed: {self.path}: {self.error()}') from exc
        if startup:
            if self.startup_frames >= self.STARTUP_FRAMES:
                self.progress_event.wait(self.STARTUP_TIMEOUT_S)
            if self.progress['ready']:
                self._confirm()
            elif self.process.poll() is not None or self.progress_event.is_set() or self.startup_frames >= self.STARTUP_FRAMES:
                self._recover_startup('No NVENC initialization confirmation before startup timeout')

    def finish(self):
        try:
            self.process.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            if self.codec != 'h264_nvenc' or self.confirmed:
                raise RuntimeError(f'Video encoder failed: {self.path}: {self.error()}') from exc
        code = self.process.wait(timeout=60)
        self._join_progress()
        if code:
            if self.codec == 'h264_nvenc' and not self.confirmed:
                self._recover_startup(f'NVENC exited with code {code}')
                return self.finish()
            raise RuntimeError(f'Video encoder exit {code}: {self.path}: {self.error()}')
        self._confirm()
        self.log.close()
        self.closed = True

    def abort(self):
        if self.closed:
            return
        self._stop()
        self.log.close()
        self.closed = True


class StreamingVideoBuffer:
    """Manual viewer recording: bounded RGB queue, encoded segments on disk.

    H.264 is encoded while the simulation runs. V seals the current segment and
    remuxes all segments, without decoding/re-encoding prior frames. Subsequent
    appends begin another segment. GIF creation reads the saved snapshot only.
    This lossy review buffer is never used for policy inputs or dataset RGB.
    """
    def __init__(self, root, *, fps=FPS, codec='auto', output_params=None, queue_size=2):
        if queue_size < 1 or fps <= 0:
            raise ValueError('Video FPS and queue size must be positive')
        if codec in (None, 'auto'):
            codec = 'libx264' if video_mode() == 'cpu' else 'h264_nvenc'
        if codec not in ('h264_nvenc', 'libx264', 'ffv1'):
            raise ValueError('Streaming viewer supports auto/h264_nvenc/libx264 or explicit ffv1')
        self.codec, self.fps = codec, fps
        self.output_params = list(output_params or [])
        Path(root).mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix='.viewer_video_', dir=root))
        self.queue = queue.Queue(maxsize=queue_size)
        self.count = self.encoded_frames = self.peak_pending = 0
        self.shape = None
        self.segments = []
        self.thread = self.encoder = None
        self.error = None
        self.cancel = threading.Event()
        self.closed = False

    def __len__(self):
        return self.count

    def _check(self):
        if self.error is not None:
            raise RuntimeError(f'Viewer streaming recording failed: {self.error}') from self.error
        if self.closed or self.cancel.is_set():
            raise RuntimeError('Viewer video buffer is closed or cancelled')

    def _put(self, item):
        while True:
            self._check()
            try:
                self.queue.put(item, timeout=.05)
                self.peak_pending = max(self.peak_pending, self.queue.qsize())
                return
            except queue.Full:
                continue

    def append(self, frame):
        self._check()
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3 or min(frame.shape) < 1:
            raise ValueError('Viewer video requires uint8 HxWxRGB')
        if self.shape is not None and frame.shape != self.shape:
            raise ValueError('Viewer video shape changed within recording')
        self.shape = frame.shape
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name='Viewer-video', daemon=True)
            self.thread.start()
        # Own pixels before the next render/step may reuse their storage.
        self._put(np.array(frame, copy=True, order='C'))
        self.count += 1

    def _run(self):
        encoder = None
        try:
            with ExitStack() as stack:
                if self.codec == 'h264_nvenc':
                    stack.enter_context(nvenc_sessions(cancel=self.cancel))
                while not self.cancel.is_set():
                    try:
                        frame = self.queue.get(timeout=.1)
                    except queue.Empty:
                        continue
                    if frame is None:
                        break
                    if self.codec != 'ffv1' and (frame.shape[0] % 2 or frame.shape[1] % 2):
                        frame = np.pad(frame, ((0, frame.shape[0] % 2), (0, frame.shape[1] % 2), (0, 0)), mode='edge')
                    if encoder is None:
                        suffix = 'mkv' if self.codec == 'ffv1' else 'mp4'
                        path = self.directory/f'part_{len(self.segments):06d}.{suffix}'
                        encoder = _Encoder(path, frame.shape, lossless=self.codec == 'ffv1',
                                           codec=self.codec, fps=self.fps, output_params=self.output_params)
                        self.encoder = encoder
                    encoder.append(frame)
                    self.encoded_frames += 1
                    del frame
                if not self.cancel.is_set() and encoder is not None:
                    encoder.finish()
                    encoder.partial.replace(encoder.path)
                    self.segments.append(encoder.path)
        except BaseException as exc:
            self.error = exc
        finally:
            if encoder is not None:
                encoder.abort()  # No-op after successful finish; also closes error paths.
            self.encoder = None
            while True:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break

    def seal(self):
        """Finish pending encoding before a V snapshot, without clearing frames."""
        self._check()
        if self.thread is not None:
            self._put(None)
            self.thread.join()
            self.thread = None
            self._check()
        if self.encoded_frames != self.count:
            raise RuntimeError('Viewer video frame count mismatch')

    def export(self, path):
        self.seal()
        if not self.count:
            return None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        playlist = self.directory/'segments.txt'
        # Generated basenames contain neither spaces nor shell/concat metacharacters.
        playlist.write_text(''.join(f"file '{p.name}'\n" for p in self.segments))
        partial = path.with_name(path.stem+'.partial'+path.suffix)
        cmd = [ffmpeg_binary(), '-hide_banner', '-nostdin', '-loglevel', 'error', '-y',
               '-f', 'concat', '-safe', '0', '-i', str(playlist), '-map', '0:v:0', '-an', '-c:v', 'copy']
        if path.suffix.lower() == '.mp4':
            cmd += ['-movflags', '+faststart']
        try:
            subprocess.run([*cmd, str(partial)], check=True, capture_output=True, timeout=60)
            if not partial.exists() or partial.stat().st_size == 0:
                raise RuntimeError('Viewer video snapshot is empty')
            partial.replace(path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        print(f'[ReplayVideo] Saved {self.count} streamed frames ({self.codec}, no re-encoding): {path}', flush=True)
        return path

    def clear(self):
        """Reset/discard: cancel encoder waits and release GPU sessions promptly."""
        self.cancel.set()
        encoder = self.encoder
        if encoder is not None and hasattr(encoder, 'process') and encoder.process.poll() is None:
            encoder.process.kill()  # Unblock a pending pipe write before join.
        if self.thread is not None:
            self.thread.join(timeout=20)
            if self.thread.is_alive():
                raise RuntimeError('Viewer video encoder did not stop')
        self.thread = self.encoder = None
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        for path in self.directory.iterdir():
            path.unlink()
        self.count = self.encoded_frames = self.peak_pending = 0
        self.shape = None
        self.segments = []
        self.error = None
        self.cancel.clear()

    def close(self):
        if self.closed:
            return
        self.clear()
        shutil.rmtree(self.directory)
        self.closed = True



class EpisodeVideoWriter:
    """One background encoder per episode, at most queue_size pending RGB pairs."""
    def __init__(self, path, *, raw, queue_size=2, review_queue=None):
        if queue_size < 1:
            raise ValueError('queue_size must be positive')
        self.raw_codec = raw_rgb_codec() if raw else None
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.raw = raw
        self.review_codec = 'libx264' if video_mode() == 'cpu' else 'h264_nvenc'
        self.owns_review_queue = review_queue is None
        self.review_queue = review_queue
        self.review_future = None
        self.queue = queue.Queue(maxsize=queue_size)
        self.shapes = None
        self.frames = 0
        self.encoded_frames = 0
        self.peak_pending = 0
        self.error = None
        self.aborted = threading.Event()
        self.encoders = {}
        self.closed = False
        self.thread = threading.Thread(target=self._run, name=f'RGB-{self.path.name}', daemon=True)
        self.thread.start()

    def _check(self):
        if self.error is not None:
            raise RuntimeError(f'Streaming recording failed: {self.error}') from self.error
        if self.aborted.is_set():
            raise RuntimeError('Streaming recording aborted')

    def _put(self, item):
        while True:
            self._check()
            try:
                self.queue.put(item, timeout=.05)
                self.peak_pending = max(self.peak_pending, self.queue.qsize())
                return
            except queue.Full:
                continue

    def append(self, frames):
        self._check()
        if self.closed:
            raise RuntimeError('Streaming recording already closed')
        if set(frames) != set(CAMERAS.values()):
            raise ValueError('Both native cameras are required')
        shapes = {k: list(v.shape) for k, v in frames.items()}
        for name, value in frames.items():
            if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3 or min(value.shape) < 1:
                raise ValueError(f'{name}: expected uint8 RGB shape')
        if self.shapes is not None and shapes != self.shapes:
            raise ValueError('Camera shape changed within an episode')
        self.shapes = shapes
        # GPU observation buffers may be reused on the next step. Own the snapshot.
        snapshot = {k: np.array(v, copy=True, order='C') for k, v in frames.items()}
        for value in snapshot.values():
            value.setflags(write=False)
        self._put(snapshot)
        self.frames += 1
        return snapshot

    def _write_frame(self, frames):
        if self.raw:
            for name in CAMERAS.values():
                frame = frames[name]
                if name not in self.encoders:
                    self.encoders[name] = _Encoder(self.path/'rgb'/f'{name}.mkv', frame.shape,
                                                   lossless=True, codec=self.raw_codec)
                self.encoders[name].append(frame)
            return  # Review reads completed sidecars; no live NVENC session.
        a, b = [frames[name] for name in CAMERAS.values()]
        if a.shape[0] != b.shape[0]:
            a, b = [np.asarray(ImageOps.pad(Image.fromarray(f), (640, 480), color=(0, 0, 0))) for f in (a, b)]
        review = np.concatenate([a, b], axis=1)
        if review.shape[0] % 2 or review.shape[1] % 2:
            review = np.pad(review, ((0, review.shape[0] % 2), (0, review.shape[1] % 2), (0, 0)))
        if 'review' not in self.encoders:
            self.encoders['review'] = _Encoder(self.path/'rgb/review_source.mkv', review.shape, lossless=True)
        self.encoders['review'].append(review)

    def _run(self):
        try:
            while not self.aborted.is_set():
                try:
                    frames = self.queue.get(timeout=.1)
                except queue.Empty:
                    continue
                if frames is None:
                    break
                self._write_frame(frames)
                self.encoded_frames += 1
                del frames
            if self.aborted.is_set():
                return
            for encoder in self.encoders.values():
                encoder.finish()
            # Publication only after every encoder completed successfully.
            for encoder in self.encoders.values():
                encoder.partial.replace(encoder.path)
        except BaseException as exc:
            self.error = exc
        finally:
            if self.error is not None or self.aborted.is_set():
                for encoder in list(self.encoders.values()):
                    encoder.abort()
            while True:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break

    def close(self, *, wait_review=True):
        if not self.closed:
            self._put(None)
            self.closed = True
        self.thread.join()
        self._check()
        if self.frames != self.encoded_frames:
            raise RuntimeError('Streaming frame count mismatch')
        if self.review_queue is None:
            self.review_queue = VideoEncodingQueue(workers=1)
        if self.frames and self.review_future is None:
            inputs = [str(encoder.path.resolve()) for encoder in self.encoders.values()]
            self.review_future = self.review_queue.submit(dict(
                output=str((self.path/'rollout.mp4').resolve()), inputs=inputs,
                shapes=[list(encoder.shape) for encoder in self.encoders.values()],
                frames=self.frames, codec=self.review_codec,
                temporary_inputs=[] if self.raw else inputs))
        if wait_review:
            try:
                if self.review_future is not None:
                    self.review_future.result()
            except BaseException:
                if self.owns_review_queue:
                    self.review_queue.abort()
                raise
            if self.owns_review_queue:
                self.review_queue.close()
        return dict(format=LOSSLESS_FORMATS[self.raw_codec] if self.raw else 'review_only', fps=FPS,
                    frames=self.frames, shapes=self.shapes, queue_capacity=self.queue.maxsize,
                    review_codec=self.review_codec if self.frames else None,
                    review_status_file='review_encoding.json',
                    peak_pending_pairs=self.peak_pending,
                    videos={name: f'rgb/{name}.mkv' for name in CAMERAS.values()} if self.raw else {})

    def abort(self):
        self.aborted.set()
        # Unblock pipe writes before joining; never publish an interrupted episode.
        for encoder in list(self.encoders.values()):
            if encoder.process.poll() is None:
                encoder.process.kill()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError('Streaming encoder failed to stop')
        self.closed = True
        if self.owns_review_queue and self.review_queue is not None:
            self.review_queue.abort()


class _VideoFrames:
    """Array-like, one-frame cache; sequential decode and bounded random access."""
    dtype = np.dtype('uint8')

    def __init__(self, path, count, shape, *, h264_rgb=False):
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError(f'Missing RGB stream: {self.path}')
        self.shape = (count, *shape)
        self.decoder = _rgb_decoder(ffmpeg_binary()) if h264_rgb else ffmpeg_binary()
        self.input_options = ['-c:v', 'h264'] if h264_rgb else []
        self.decoder_threads = int(os.environ.get('SO101_RAW_DECODER_THREADS', '4'))
        if self.decoder_threads < 1:
            raise ValueError('SO101_RAW_DECODER_THREADS must be positive')
        self.process = None
        self.index = -1
        self.frame = None
        self.log = None

    def __getitem__(self, index):
        if isinstance(index, (slice, list, np.ndarray)):
            indices = np.arange(self.shape[0])[index]
            return np.stack([self[int(i)] for i in np.atleast_1d(indices)])
        index = int(index)
        if index < 0:
            index += self.shape[0]
        if not 0 <= index < self.shape[0]:
            raise IndexError(index)
        if index == self.index:
            return self.frame
        if self.process is None or index < self.index:
            self.close()
            self.log = tempfile.TemporaryFile()
            # Reading only the action rows leaves the terminal frame unread.
            # An early decoder shutdown must never leave the operator's TTY in raw mode.
            self.process = subprocess.Popen([self.decoder, '-hide_banner', '-nostdin', '-loglevel', 'error',
                '-threads', str(self.decoder_threads), *self.input_options, '-i', str(self.path),
                '-map', '0:v:0', '-vsync', '0',
                '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self.log)
            self.index = -1
        size = int(np.prod(self.shape[1:]))
        while self.index < index:
            data = self.process.stdout.read(size)
            if len(data) != size:
                raise ValueError(f'Truncated RGB stream: {self.path}, frame {self.index+1}')
            self.frame = np.frombuffer(data, np.uint8).reshape(self.shape[1:])
            self.index += 1
        if index == self.shape[0] - 1:
            if self.process.stdout.read(1) or self.process.wait(timeout=10) != 0:
                raise ValueError(f'RGB stream count/decoder mismatch: {self.path}')
        return self.frame

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=5)
            self.process.stdout.close()
            self.log.close()
            self.process = None


@contextmanager
def load_raw_episode(path, *, include_rgb=True):
    """Read embedded NPZ RGB or lossless MKV streams, with deterministic cleanup."""
    path = Path(path)
    if path.suffix == '.npz':
        path = path.parent
    videos = []
    try:
        with np.load(path/'trajectory.npz', allow_pickle=False) as archive:
            raw = {key: archive[key] for key in archive.files if include_rgb or key not in CAMERAS.values()}
        metadata = json.loads((path/'metadata.json').read_text())
        storage = metadata.get('camera_storage', {})
        if include_rgb and storage.get('format') in LOSSLESS_FORMATS.values():
            if storage['fps'] != FPS:
                raise ValueError('RGB stream FPS mismatch')
            for camera in CAMERAS.values():
                relative = Path(storage['videos'][camera])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('RGB sidecar must stay within the episode')
                value = _VideoFrames(path/relative, storage['frames'], storage['shapes'][camera],
                                     h264_rgb=storage['format'] == LOSSLESS_FORMATS['libx264rgb'])
                raw[camera] = value
                videos.append(value)
        yield raw
    finally:
        for video in videos:
            video.close()
