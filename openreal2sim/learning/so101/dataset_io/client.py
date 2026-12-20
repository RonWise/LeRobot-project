"""Python 3.9 simulation client for the pinned, isolated LeRobot runtimes.

Jobs and source episodes stay on the shared /app volume. No Docker socket, shell
execution, network service, or LeRobot dependency is required in the simulator.
"""
import argparse
import json
import math
import time
import uuid
from pathlib import Path

from . import FORMAT_VERSION, READ_VERSIONS
from .jobs import atomic_json, JobControl, JobCancelled, CancellationPending

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_QUEUE = ROOT / 'outputs/lerobot_io_queue'


class DatasetClient:
    def __init__(self, queue=DEFAULT_QUEUE, version=FORMAT_VERSION, timeout=1800,
                 *, start_timeout=1800, total_timeout=None, cancel_timeout=20, export_workers=4):
        if version not in READ_VERSIONS:
            raise ValueError(f'Unsupported LeRobot format {version}')
        for value in (timeout, start_timeout, cancel_timeout, total_timeout):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError('Dataset timeouts must be finite and positive')
        if isinstance(export_workers, bool) or not isinstance(export_workers, int) or export_workers < 1:
            raise ValueError('Export workers must be a positive integer')
        self.export_workers = export_workers
        self.queue = Path(queue).resolve() / version
        self.version = version
        self.timeout, self.start_timeout = timeout, start_timeout
        self.total_timeout, self.cancel_timeout = total_timeout, cancel_timeout

    def check(self):
        heartbeat = self.queue / 'ready.json'
        if not heartbeat.exists() or time.time() - heartbeat.stat().st_mtime > 15:
            raise RuntimeError('LeRobot I/O worker unavailable. From repo root run: ' +
                               ('make up-v21' if self.version == 'v2.1' else 'make up'))
        ready = json.loads(heartbeat.read_text())
        if ready['format'] != self.version:
            raise RuntimeError('LeRobot worker version mismatch')

    def submit(self, operation, *, job=None, **kwargs):
        if job is not None and (Path(job)/'request.json').exists():
            return Path(job)
        self.check()
        job = Path(job) if job is not None else self.queue / uuid.uuid4().hex
        job.mkdir(exist_ok=True)
        # A session persists the destination job BEFORE making it visible to the
        # worker. Resuming the same job never submits another export.
        with JobControl(job).locked():
            if not (job/'request.json').exists():
                budget = self.total_timeout or max(3600, 1800 + 120*len(kwargs.get('episodes', [])))
                atomic_json(job/'budget.json', dict(submitted_at=time.time(), total_timeout=budget))
                atomic_json(job/'request.json', dict(operation=operation, **kwargs))
        print(f'[LeRobot] job={job}', flush=True)
        return job

    def request(self, operation, **kwargs):
        return self.wait(self.submit(operation, **kwargs))

    def cancel(self, job):
        return JobControl(job).cancel()

    @staticmethod
    def _value(job, result):
        if result.get('status') == 'cancelled':
            raise JobCancelled(f'LeRobot job cancelled: {job}')
        if not result.get('ok'):
            raise RuntimeError(f"LeRobot job failed: {result.get('error')}; details in {job}")
        return result['value']

    def wait(self, job):
        job = Path(job)
        try:
            return self._wait(job)
        except (KeyboardInterrupt, TimeoutError) as exc:
            self.cancel(job)
            atomic_json(job/'client_status.json', dict(status='cancelling', reason=str(exc)))
            print(f'[LeRobot] CANCELLING job={job}; waiting for worker acknowledgement', flush=True)
            deadline = time.monotonic()+self.cancel_timeout
            try:
                while time.monotonic() < deadline:
                    result = JobControl(job).result()
                    if result is not None:
                        status = 'complete' if result.get('ok') else result.get('status', 'failed')
                        atomic_json(job/'client_status.json', dict(status=status))
                        if result.get('ok'):
                            return result['value']  # The commit preceded cancellation.
                        if result.get('status') != 'cancelled':
                            return self._value(job, result)
                        raise exc
                    time.sleep(.05)
            except KeyboardInterrupt:
                if JobControl(job).result() is not None:
                    raise
                raise CancellationPending(f'Cancellation requested, not yet acknowledged: {job}') from exc
            raise CancellationPending(f'Cancellation requested, not yet acknowledged: {job}') from exc

    def _wait(self, job):
        request = json.loads((job/'request.json').read_text())
        budget_path = job/'budget.json'
        budget = json.loads(budget_path.read_text()) if budget_path.exists() else {}
        submitted = budget.get('submitted_at', time.time())
        total = budget.get('total_timeout', self.total_timeout or 3600)
        start = time.monotonic(); last_activity = start; next_message = start
        last_progress = None; running = False
        while True:
            result = JobControl(job).result()
            if result is not None:
                return self._value(job, result)
            path = job/'progress.json'
            progress = json.loads(path.read_text()) if path.exists() else None
            now = time.monotonic()
            if progress is not None and progress != last_progress:
                last_activity = now; running = True
            if time.time()-submitted > total:
                raise TimeoutError(f'Total dataset job budget exceeded ({total}s): {job}')
            if not running and time.time()-submitted > self.start_timeout:
                raise TimeoutError(f'Dataset worker queue wait exceeded {self.start_timeout}s: {job}')
            if running and now-last_activity > self.timeout:
                raise TimeoutError(f'No dataset progress for {self.timeout}s: {job}')
            if now >= next_message or progress != last_progress:
                details = {k:v for k,v in (progress or {}).items() if k != 'updated_at'}
                print(f'[LeRobot] {request["operation"]} elapsed={now-start:.0f}s {details or "waiting for worker"}', flush=True)
                next_message = now+10
            last_progress = progress
            time.sleep(.05)


def add_arguments(parser, *, read=True):
    if read:
        parser.add_argument('--lerobot_root', '--lerobot-root', help='Read a local LeRobot v2.1 or v3.0 dataset (path visible to data worker).')
        parser.add_argument('--lerobot_episode', '--lerobot-episode', type=int, default=0)
        parser.add_argument('--lerobot_units', choices=['auto', 'radians', 'hardware_degrees_percent'], default='auto')
        parser.add_argument('--lerobot_calibration', help='Follower calibration JSON; required for hardware degrees/percent unless a frozen profile is provided.')
        parser.add_argument('--lerobot_profile', help='Versioned SO101 coordinate profile; checked against calibration when both are supplied.')
    parser.add_argument('--lerobot_output', '--lerobot-output', help='New dataset directory; never overwrites an existing dataset.')
    parser.add_argument('--lerobot_format', '--lerobot-format', choices=READ_VERSIONS, default=FORMAT_VERSION)
    parser.add_argument('--lerobot_repo_id', '--lerobot-repo-id', default='local/so101_sim')
    parser.add_argument('--lerobot_export_workers', type=int, default=4, help='Parallel dataset parts; 1 selects sequential export. Bounded by shared NVENC capacity.')
    parser.add_argument('--lerobot_task', '--lerobot-task', help='Task text for generated demonstrations.')
    parser.add_argument('--lerobot_start_timeout', type=float, default=1800, help='Maximum queue wait in seconds.')
    parser.add_argument('--lerobot_idle_timeout', type=float, default=1800, help='Maximum seconds without export progress.')
    parser.add_argument('--lerobot_total_timeout', type=float, default=None, help='Total job budget; default max(3600, 1800 + 120 * episodes) seconds.')
    parser.add_argument('--lerobot_queue', '--lerobot-queue', default=str(DEFAULT_QUEUE))


def client_from_args(args):
    return DatasetClient(args.lerobot_queue, args.lerobot_format,
        timeout=getattr(args, 'lerobot_idle_timeout', 1800),
        start_timeout=getattr(args, 'lerobot_start_timeout', 1800),
        total_timeout=getattr(args, 'lerobot_total_timeout', None),
        export_workers=getattr(args, 'lerobot_export_workers', 4))


def read_from_args(args):
    root = str(Path(args.lerobot_root).absolute())
    calibration = str(Path(args.lerobot_calibration).absolute()) if args.lerobot_calibration else None
    profile = getattr(args, 'lerobot_profile', None)
    return client_from_args(args).request('read', root=root,
        episode=args.lerobot_episode, units=args.lerobot_units, calibration=calibration,
        profile=str(Path(profile).absolute()) if profile else None)


class DatasetSession:
    """One output dataset, many episode boundaries; raw recovery data retained."""
    def __init__(self, output, client, repo_id='local/so101_sim'):
        self.output = Path(output).resolve()
        if self.output.exists():
            raise FileExistsError(self.output)
        client.check()
        self.client, self.repo_id = client, repo_id
        self.export_workers = client.export_workers
        self.staging = client.queue / ('session_' + uuid.uuid4().hex)
        self.staging.mkdir()
        self.episodes = []
        self.closed = False
        self.job = None
        atomic_json(self.staging / 'session.json', dict(output=str(self.output), format=client.version, repo_id=repo_id, export_workers=self.export_workers))

    @classmethod
    def resume(cls, staging, client):
        self = cls.__new__(cls)
        self.staging = Path(staging)
        meta = json.loads((self.staging/'session.json').read_text())
        if meta['format'] != client.version:
            raise ValueError('Session format does not match worker')
        self.output, self.repo_id, self.client = Path(meta['output']), meta['repo_id'], client
        self.export_workers = meta.get('export_workers', client.export_workers)
        path = self.staging/'episodes.json'
        self.episodes = json.loads(path.read_text()) if path.exists() else []
        self.closed = False
        path = self.staging/'job.json'
        self.job = Path(json.loads(path.read_text())['job']) if path.exists() else None
        return self

    def add(self, path):
        if self.job is not None or self.closed:
            raise RuntimeError('Cannot append to a submitted dataset session')
        path = str(Path(path).resolve())
        if path not in self.episodes:
            self.episodes.append(path)
            atomic_json(self.staging / 'episodes.json', self.episodes)

    def retry_failed(self):
        if self.job is None:
            return
        result = JobControl(self.job).result()
        if result is None or result.get('ok'):
            raise RuntimeError('Retry requires a finished, unsuccessful job')
        if self.output.exists():
            raise FileExistsError(self.output)
        previous = self.job
        self.job = self.client.queue / uuid.uuid4().hex
        atomic_json(self.staging/'job.json', dict(job=str(self.job), previous_job=str(previous)))
        self.closed = False

    def close(self):
        if self.closed:
            return
        if not self.episodes:
            self.closed = True
            print('[LeRobot] No nonempty episodes; no dataset created.', flush=True)
            return
        if self.job is None:
            self.job = self.client.queue / uuid.uuid4().hex
            atomic_json(self.staging/'job.json', dict(job=str(self.job)))
        self.client.submit('write', job=self.job, output=str(self.output), repo_id=self.repo_id,
                           episodes=self.episodes, export_workers=self.export_workers)
        result = self.client.wait(self.job)
        self.closed = True
        print('[LeRobot] Saved and reloaded:', json.dumps(result), flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description='Resume waiting for an existing dataset job or export retained episodes.')
    parser.add_argument('--resume-session', required=True)
    parser.add_argument('--retry-failed', action='store_true', help='Start a new job only after acknowledged cancellation/failure; retain old artifacts.')
    args = parser.parse_args()
    staging = Path(args.resume_session).resolve()
    meta = json.loads((staging/'session.json').read_text())
    client = DatasetClient(staging.parent.parent, version=meta['format'])
    session = DatasetSession.resume(staging, client)
    if args.retry_failed:
        session.retry_failed()
    session.close()


if __name__ == '__main__':
    main()
