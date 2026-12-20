"""Per-job cancellation and atomic publication shared by client and worker."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import time
import uuid


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(value, indent=2, default=str) + '\n')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_directories(stage, output, *, sidecar=None):
    """Publish the sidecar before the dataset, refusing any existing destination.

    The caller holds the job's cancellation lock. An ordinary rename failure
    restores the sidecar to staging. A hard process kill between renames can
    leave an orphan sidecar; a retry refuses to overwrite it.
    """
    stage, output = Path(stage), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if sidecar is None:
        stage.rename(output)
        return
    source, target = map(Path, sidecar)
    if target.exists():
        raise FileExistsError(target)
    source.rename(target)
    try:
        stage.rename(output)
    except BaseException:
        target.rename(source)
        raise


class JobCancelled(RuntimeError):
    pass


class CancellationPending(RuntimeError):
    """The request is durable, but termination has not been acknowledged."""


class JobControl:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def locked(self):
        with (self.path/'control.lock').open('a+b') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def result(self):
        path = self.path/'result.json'
        return json.loads(path.read_text()) if path.exists() else None

    def is_set(self):
        return (self.path/'cancel.json').exists()

    def wait(self, seconds):
        deadline = time.monotonic() + seconds
        while not self.is_set() and time.monotonic() < deadline:
            time.sleep(min(.05, max(0, deadline-time.monotonic())))
        return self.is_set()

    def check(self):
        if self.is_set():
            raise JobCancelled(f'Cancelled dataset job: {self.path}')

    def cancel(self):
        with self.locked():
            result = self.result()
            if result is None and not self.is_set():
                atomic_json(self.path/'cancel.json', {'requested_at':time.time()})
            return result

    def finish(self, result):
        with self.locked():
            if self.result() is None:
                atomic_json(self.path/'result.json', result)

    def publish(self, stage, output, value, *, sidecar=None):
        # Cancellation and the commit share a lock: a cancellation that wins
        # this lock prevents publication; an already committed result wins later.
        with self.locked():
            self.check()
            publish_directories(stage, output, sidecar=sidecar)
            atomic_json(self.path/'result.json', {'ok':True, 'value':value})
