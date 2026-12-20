"""Focus-scoped X11 F keys for viewers whose bindings expose no function keys.

The small subprocess keeps polling independent of GPU calls holding Python's
GIL. It reads only F-key states while this viewer process owns keyboard focus.
"""
from pathlib import Path
import os
import subprocess
import sys


class FocusedFunctionKeys:
    def __init__(self):
        self.worker = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()), str(os.getpid())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        os.set_blocking(self.worker.stdout.fileno(), False)
        self.pending = {}
        self.buffer = b''
        self.window = None
        self.failed = False

    def pressed(self, key):
        while True:
            try:
                chunk = os.read(self.worker.stdout.fileno(), 65536)
            except BlockingIOError:
                break
            if not chunk:
                if self.worker.poll() not in (None, 0) and not self.failed:
                    self.failed = True
                    detail = self.worker.stderr.read().decode(errors='replace').strip()
                    print(f'[Replay] X11 function-key reader unavailable: {detail}; use Scene axes UI.')
                break
            self.buffer += chunk
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if line == b'CLEAR':
                self.pending.clear()
            elif line.startswith(b'WINDOW '):
                self.window = int(line.split()[1])
            elif line.startswith(b'F') and line[1:].isdigit():
                name = line.decode('ascii')
                self.pending[name] = self.pending.get(name, 0) + 1
        if self.pending.get(key, 0):
            self.pending[key] -= 1
            return True
        return False

    def close(self):
        if self.worker.stdin and not self.worker.stdin.closed:
            self.worker.stdin.close()  # EOF asks the worker to stop.
        try:
            self.worker.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.worker.terminate()
            self.worker.wait(timeout=1)
        self.worker.stdout.close()
        self.worker.stderr.close()


def _worker(owner_pid):
    import ctypes as C
    import ctypes.util
    import select

    lib = C.CDLL(ctypes.util.find_library('X11') or 'libX11.so.6')
    specs = {
        'XOpenDisplay': ([C.c_char_p], C.c_void_p),
        'XCloseDisplay': ([C.c_void_p], C.c_int),
        'XGetInputFocus': ([C.c_void_p, C.POINTER(C.c_ulong), C.POINTER(C.c_int)], C.c_int),
        'XInternAtom': ([C.c_void_p, C.c_char_p, C.c_int], C.c_ulong),
        'XKeysymToKeycode': ([C.c_void_p, C.c_ulong], C.c_ubyte),
        'XQueryKeymap': ([C.c_void_p, C.c_void_p], C.c_int),
        'XGetWindowProperty': ([C.c_void_p, C.c_ulong, C.c_ulong, C.c_long, C.c_long,
            C.c_int, C.c_ulong, C.POINTER(C.c_ulong), C.POINTER(C.c_int),
            C.POINTER(C.c_ulong), C.POINTER(C.c_ulong), C.POINTER(C.c_void_p)], C.c_int),
        'XFree': ([C.c_void_p], C.c_int),
    }
    for name, (args, result) in specs.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    # Focus can change or a window can disappear between XGetInputFocus and
    # XGetWindowProperty. Handle BadWindow in this private worker only; never
    # replace the simulator process's X11 error handler.
    class XError(C.Structure):
        _fields_ = [('type', C.c_int), ('display', C.c_void_p), ('resourceid', C.c_ulong),
                    ('serial', C.c_ulong), ('error_code', C.c_ubyte),
                    ('request_code', C.c_ubyte), ('minor_code', C.c_ubyte)]
    errors = []
    ErrorCallback = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(XError))

    @ErrorCallback
    def on_error(display, event):
        if event.contents.error_code != 3:  # BadWindow is an expected focus race.
            errors.append(int(event.contents.error_code))
        return 0

    lib.XSetErrorHandler.argtypes = [ErrorCallback]
    lib.XSetErrorHandler.restype = C.c_void_p
    lib.XSetErrorHandler(on_error)
    display = lib.XOpenDisplay(None)
    if not display:
        raise RuntimeError('Cannot open the viewer X11 display')
    pid_atom = lib.XInternAtom(display, b'_NET_WM_PID', 0)
    codes = {f'F{i}': int(lib.XKeysymToKeycode(display, 0xFFBE+i-1)) for i in range(1, 26)}
    keys = (C.c_ubyte * 32)()
    held = set()
    previous_window = None
    try:
        while not select.select([sys.stdin], [], [], .005)[0]:
            if errors:
                raise RuntimeError(f'X11 function-key input error: {errors[0]}')
            focus, revert = C.c_ulong(), C.c_int()
            lib.XGetInputFocus(display, C.byref(focus), C.byref(revert))
            owned = False
            if focus.value > 1:
                actual_type, fmt = C.c_ulong(), C.c_int()
                count, remaining, data = C.c_ulong(), C.c_ulong(), C.c_void_p()
                status = lib.XGetWindowProperty(display, focus.value, pid_atom, 0, 1, 0, 6,
                    C.byref(actual_type), C.byref(fmt), C.byref(count), C.byref(remaining), C.byref(data))
                try:
                    owned = (status == 0 and fmt.value == 32 and count.value == 1 and
                             bool(data.value) and C.cast(data, C.POINTER(C.c_ulong))[0] == owner_pid)
                finally:
                    if data.value:
                        lib.XFree(data)
            if not owned:
                if previous_window is not None:
                    print('CLEAR', flush=True)
                held.clear()
                previous_window = None
                continue
            if previous_window != focus.value:
                print(f'WINDOW {focus.value}', flush=True)
                previous_window = focus.value
            lib.XQueryKeymap(display, keys)
            down = {name for name, code in codes.items() if code and keys[code//8] & (1 << (code%8))}
            for name in sorted(down-held):
                print(name, flush=True)
            held = down
    finally:
        lib.XCloseDisplay(display)


if __name__ == '__main__':
    _worker(int(sys.argv[1]))
