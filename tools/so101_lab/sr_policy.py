"""Own one reconnectable policy server for the lifetime of an SR run."""
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid


class SharedPolicy:
    """Host side. Defer GPU startup until a batch actually needs inference."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.path = Path("outputs") / f"sr_{uuid.uuid4().hex}.sock"
        self.process = None

    def socket(self):
        if self.process is None:
            command = ["make", "sr-policy", f"CHECKPOINT={self.checkpoint}", f"SR_POLICY_SOCKET={self.path}"]
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, start_new_session=True)
            deadline = time.monotonic() + 240
            while not self.path.is_socket() and self.process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("SR policy startup timed out")
                time.sleep(0.2)
        if self.process.poll() is not None or not self.path.is_socket():
            raise RuntimeError(f"SR policy server stopped unexpectedly ({self.path})")
        return self.path

    def close(self):
        if self.process is None:
            return
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        if code:
            raise subprocess.CalledProcessError(code, self.process.args)


def main():
    # Container side. docker exec -i forwards EOF even when the host process
    # disappears. Interrupt accept()/recv() so serve() closes its own listener.
    def watch_owner():
        while os.read(0, 4096):
            pass
        os.kill(os.getpid(), signal.SIGINT)

    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        threading.Thread(target=watch_owner, daemon=True).start()
        from openreal2sim.learning.so101.policy_server import main as serve
        serve()  # Default mode accepts a new viewer after each disconnect.
    except KeyboardInterrupt:
        print("[Policy] SR session closed", flush=True)


if __name__ == "__main__":
    main()
