"""Disk-backed review jobs and shared NVENC leases across local containers.

Only paths/metadata wait in the job queue. RGB stays in lossless files, so an
episode awaiting an encoder cannot block another episode's frame producer.
"""
from concurrent.futures import Future
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

from ..contract import FPS
from .video_acceleration import ffmpeg_binary, is_nvenc_busy, video_mode


class VideoEncodingCancelled(RuntimeError):
    pass


def session_capacity():
    slots = int(os.environ.get('SO101_NVENC_SESSIONS', '8'))
    if slots < 1:
        raise ValueError('SO101_NVENC_SESSIONS must be positive')
    return slots


@contextmanager
def nvenc_sessions(count=1, *, root=None, slots=None, timeout=None, cancel=None):
    """Reserve N slots atomically; flock releases them even if a process dies."""
    slots = session_capacity() if slots is None else slots
    timeout = float(os.environ.get('SO101_NVENC_WAIT_SECONDS', '300')) if timeout is None else timeout
    if not 1 <= count <= slots:
        raise ValueError(f'Cannot reserve {count} NVENC sessions with budget {slots}')
    root = Path(root or os.environ.get('SO101_NVENC_LOCK_DIR') or
                Path(__file__).resolve().parents[4]/'outputs/.nvenc_sessions')
    root.mkdir(parents=True, exist_ok=True)
    cancel = cancel or threading.Event()
    deadline, next_log = time.monotonic()+timeout, time.monotonic()+10
    handles = []
    try:
        while True:
            if cancel.is_set():
                raise VideoEncodingCancelled('Cancelled while waiting for NVENC')
            # Serialise the acquisition attempt, never the encoding itself.
            with (root/'acquire.lock').open('a+b') as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                for slot in range(slots):
                    handle = (root/f'slot_{slot:03d}.lock').open('a+b')
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        handle.close()
                        continue
                    handles.append(handle)
                    if len(handles) == count:
                        break
                if len(handles) == count:
                    break
                for handle in handles:
                    handle.close()
                handles.clear()
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Waiting for {count}/{slots} NVENC slots timed out; source RGB retained')
            if time.monotonic() >= next_log:
                print(f'[Video queue] waiting for {count} NVENC slots; shared budget={slots}', flush=True)
                next_log = time.monotonic()+10
            cancel.wait(.1)
        yield
    finally:
        for handle in handles:
            handle.close()


def _status(job, status, **details):
    path = Path(job['output']).parent/'review_encoding.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(job, status=status, updated_at=time.time(), **details), indent=2)+'\n')
    temp.replace(path)


def _run_ffmpeg(cmd, cancel, log_path, timeout):
    with log_path.open('wb') as log:
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)
        deadline = time.monotonic()+timeout
        try:
            while process.poll() is None:
                if cancel.wait(.1):
                    raise VideoEncodingCancelled('Cancelled during review encoding')
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Review encoding exceeded {timeout}s: {log_path}')
            return process.returncode
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)


def _validate_review(path, count):
    ffprobe = shutil.which('ffprobe') or str(Path(ffmpeg_binary()).with_name('ffprobe'))
    result = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,nb_frames,avg_frame_rate', '-of', 'json', str(path)],
        capture_output=True, check=True, timeout=30)
    stream = json.loads(result.stdout)['streams'][0]
    numerator, denominator = map(int, stream['avg_frame_rate'].split('/'))
    if stream['codec_name'] != 'h264' or int(stream['nb_frames']) != count or numerator != FPS*denominator:
        raise RuntimeError(f'Review video contract mismatch: {path}: {stream}, expected {count} frames at {FPS} Hz')


def encode_review(job, cancel):
    """Encode a completed episode; GPU busy retries the whole retained source."""
    output = Path(job['output'])
    partial = output.with_name(output.name+'.partial')
    if output.exists():
        raise FileExistsError(output)
    cmd = [ffmpeg_binary(), '-hide_banner', '-nostdin', '-loglevel', 'error', '-nostats', '-y',
           '-filter_threads', '1', '-filter_complex_threads', '1']
    decoder_threads=int(job.get('decoder_threads', 1))
    if decoder_threads < 1:
        raise ValueError('Review decoder threads must be positive')
    for source in job['inputs']:
        cmd += ['-threads', str(decoder_threads), '-i', source]
    if len(job['inputs']) == 2:
        if job['shapes'][0][0] != job['shapes'][1][0]:
            filters = ';'.join(f'[{i}:v]scale=640:480:force_original_aspect_ratio=decrease,'
                f'pad=640:480:(ow-iw)/2:(oh-ih)/2:black[v{i}]' for i in range(2))
            filters += ';[v0][v1]'
        else:
            filters = '[0:v][1:v]'
        filters += 'hstack=inputs=2,pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p[v]'
        cmd += ['-filter_complex', filters, '-map', '[v]']
    else:
        cmd += ['-map', '0:v:0', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p']
    codec = job['codec']
    options = (['-preset', 'fast', '-cq', '20', '-rc', 'vbr', '-b:v', '0']
               if codec == 'h264_nvenc' else ['-preset', 'veryfast', '-crf', '20'])
    cmd += ['-an', '-vsync', '0', '-c:v', codec, *options, '-pix_fmt', 'yuv420p',
            '-threads', '1', '-movflags', '+faststart', '-f', 'mp4', str(partial)]
    deadline = time.monotonic()+float(os.environ.get('SO101_NVENC_WAIT_SECONDS', '300'))
    attempts = 0
    while True:
        attempts += 1
        # A CPU encoder is only reachable through the explicit `cpu` setting.
        if codec == 'h264_nvenc':
            with nvenc_sessions(cancel=cancel, timeout=max(.1, deadline-time.monotonic())):
                code = _run_ffmpeg(cmd, cancel, output.with_suffix('.encoding.log'),
                                   max(300, job['frames']/FPS*10))
        else:
            code = _run_ffmpeg(cmd, cancel, output.with_suffix('.encoding.log'),
                               max(300, job['frames']/FPS*10))
        if code == 0:
            break
        error = output.with_suffix('.encoding.log').read_text(errors='replace')[-4000:]
        if codec != 'h264_nvenc' or not is_nvenc_busy(error) or time.monotonic() >= deadline:
            raise RuntimeError(f'Review encoder failed; sources retained: {output}: {error}')
        print(f'[Video queue] NVENC busy outside shared pool; retry={attempts} GPU only: {output}', flush=True)
        if cancel.wait(1):
            raise VideoEncodingCancelled('Cancelled while retrying busy NVENC')
    _validate_review(partial, job['frames'])
    if cancel.is_set():
        raise VideoEncodingCancelled('Cancelled before publishing review')
    partial.replace(output)
    # Native RGB sidecars are permanent. Only review-only temporary sources go.
    for source in job.get('temporary_inputs', []):
        Path(source).unlink()


class VideoEncodingQueue:
    """Bounded queue of disk paths; each completed job frees its NVENC lease."""
    def __init__(self, workers=None, pending_limit=64, max_jobs=None):
        workers = int(os.environ.get('SO101_REVIEW_WORKERS', str(session_capacity()))) if workers is None else workers
        if max_jobs is not None:
            if max_jobs < 1:
                raise ValueError('Review max_jobs must be positive')
            workers = min(workers, max_jobs)
        # Two camera decoders per job, at most 16 decoder threads by default.
        # Keep eight parallel NVENC jobs for throughput; short collections can
        # spend the unused decoder budget on faster per-video completion.
        self.decoder_threads = int(os.environ.get('SO101_REVIEW_DECODER_THREADS',
            str(min(4, max(1, 16//(2*max(workers, 1)))))))
        if self.decoder_threads < 1:
            raise ValueError('Review decoder threads must be positive')
        if workers < 1 or pending_limit < 1:
            raise ValueError('Video queue workers and pending limit must be positive')
        self.jobs = queue.Queue(maxsize=pending_limit)
        self.cancel = threading.Event()
        self.condition = threading.Condition()
        self.counts = dict(pending=0, active=0, completed=0, failed=0, cancelled=0)
        self.errors = []
        self.closed = False
        self.threads = [threading.Thread(target=self._work, name=f'NVENC-queue-{i}', daemon=True)
                        for i in range(workers)]
        print(f'[Video queue] START workers={workers} decoder_threads_per_camera={self.decoder_threads} pending_limit={pending_limit} NVENC_shared_slots={session_capacity()}', flush=True)
        for thread in self.threads:
            thread.start()

    def stats(self):
        with self.condition:
            return self.counts.copy()

    def submit(self, job):
        if self.closed or self.cancel.is_set():
            raise RuntimeError('Video queue is closed')
        job = dict(job, decoder_threads=self.decoder_threads)
        future = Future()
        _status(job, 'queued')
        with self.condition:
            self.counts['pending'] += 1
        try:
            while True:
                if self.cancel.is_set():
                    raise VideoEncodingCancelled('Cancelled while enqueueing review')
                try:
                    self.jobs.put((job, future), timeout=.1)
                    break
                except queue.Full:
                    continue
        except BaseException:
            with self.condition:
                self.counts['pending'] -= 1
                self.condition.notify_all()
            _status(job, 'cancelled', error='Interrupted before enqueueing')
            raise
        print(f'[Video queue] QUEUED {job["output"]}: {self.stats()}', flush=True)
        return future

    def _work(self):
        while True:
            item = self.jobs.get()
            if item is None:
                self.jobs.task_done()
                return
            job, future = item
            with self.condition:
                self.counts['pending'] -= 1
                self.counts['active'] += 1
            started = time.monotonic()
            status, details = 'done', {}
            failure = None
            try:
                if self.cancel.is_set():
                    raise VideoEncodingCancelled('Cancelled before encoding')
                _status(job, 'running')
                encode_review(job, self.cancel)
                _status(job, 'done', encoding_wall_s=time.monotonic()-started)
            except BaseException as exc:
                failure = exc
                status = 'cancelled' if isinstance(exc, VideoEncodingCancelled) else 'failed'
                details['error'] = str(exc)
                try:
                    _status(job, status, **details)
                except OSError as status_error:
                    details['status_error'] = str(status_error)
                with self.condition:
                    self.errors.append(exc)
            finally:
                if failure is None:
                    future.set_result(job['output'])
                else:
                    future.set_exception(failure)
                with self.condition:
                    self.counts['active'] -= 1
                    self.counts['completed' if status == 'done' else status] += 1
                    self.condition.notify_all()
                self.jobs.task_done()
                print(f'[Video queue] {status.upper()} {job["output"]}: {self.stats()} {details or ""}', flush=True)

    def close(self):
        if not self.closed:
            print(f'[Video queue] DRAIN waiting for videos: {self.stats()}', flush=True)
            with self.condition:
                while self.counts['pending'] or self.counts['active']:
                    if not self.condition.wait(10):
                        print(f'[Video queue] DRAIN {self.counts}', flush=True)
            self.closed = True
            for _ in self.threads:
                self.jobs.put(None)
            for thread in self.threads:
                thread.join()
            print(f'[Video queue] FINISHED {self.stats()}', flush=True)
        if self.errors:
            raise RuntimeError(f'Video queue failed; source files retained: {self.errors[0]}') from self.errors[0]
        return self.stats()

    def abort(self):
        self.cancel.set()
        try:
            self.close()
        except RuntimeError:
            pass


def main():
    """Resume queued/failed review jobs after a cancelled or interrupted run."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    jobs = VideoEncodingQueue()
    try:
        for path in sorted(args.root.rglob('review_encoding.json')):
            job = json.loads(path.read_text())
            if Path(job['output']).exists():
                _validate_review(job['output'], job['frames'])
                _status(job, 'done')
                continue
            for key in ('status', 'updated_at', 'error', 'encoding_wall_s'):
                job.pop(key, None)
            # Explicit current mode also applies to resuming historical jobs.
            job['codec'] = 'libx264' if video_mode() == 'cpu' else 'h264_nvenc'
            jobs.submit(job)
        jobs.close()
    finally:
        jobs.abort()


if __name__ == '__main__':
    main()
