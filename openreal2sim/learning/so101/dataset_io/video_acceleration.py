"""Prefer NVIDIA hardware encoding only after a real encode probe succeeds."""
import io
import os
import shutil
import subprocess
import time

import numpy as np


def ffmpeg_binary():
    binary = shutil.which('ffmpeg')
    if binary:
        return binary
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_nvenc(shapes, backend):
    try:
        for h, w, _ in shapes:
            if backend == 'ffmpeg':
                result = subprocess.run([ffmpeg_binary(), '-hide_banner', '-loglevel', 'error',
                    '-f', 'lavfi', '-i', f'color=size={w}x{h}:rate=20', '-frames:v', '2',
                    '-c:v', 'h264_nvenc', '-preset', 'fast', '-cq', '20', '-pix_fmt', 'yuv420p',
                    '-f', 'null', '-'], capture_output=True, timeout=15)
                if result.returncode:
                    return False, result.stderr.decode(errors='replace')[-700:].strip()
            elif backend == 'pyav':
                import av
                with av.open(io.BytesIO(), mode='w', format='mp4') as output:
                    stream = output.add_stream('h264_nvenc', rate=20, options={'cq':'20'})
                    stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
                    for i in range(2):
                        frame = av.VideoFrame.from_ndarray(np.zeros((h,w,3), np.uint8), format='rgb24')
                        frame.pts = i
                        for packet in stream.encode(frame): output.mux(packet)
                    for packet in stream.encode(): output.mux(packet)
            else:
                raise ValueError(f'Unsupported encoder backend: {backend}')
        return True, ''
    except Exception as exc:
        return False, f'{type(exc).__name__}: {exc}'


def video_mode(mode=None):
    mode = mode or os.environ.get('SO101_VIDEO_ENCODER', 'auto')
    if mode not in ('auto', 'cpu', 'nvenc'):
        raise ValueError('SO101_VIDEO_ENCODER must be auto, cpu or nvenc')
    return mode


def is_nvenc_busy(error):
    return ('incompatible client key (21)' in error.lower() or
            'too many concurrent sessions' in error.lower())


def select_h264_encoder(shapes, *, backend, mode=None):
    """Called under a shared NVENC lease by export; CPU is explicit opt-in only."""
    mode = video_mode(mode)
    cpu = 'libx264' if backend == 'ffmpeg' else 'h264'
    if mode == 'cpu':
        return cpu
    deadline = time.monotonic()+float(os.environ.get('SO101_NVENC_WAIT_SECONDS', '300'))
    while True:
        ok, reason = probe_nvenc(tuple(tuple(s) for s in shapes), backend)
        if ok or not is_nvenc_busy(reason) or time.monotonic() >= deadline:
            break
        print(f'[Video queue] {backend}: waiting for NVENC; no CPU fallback: {reason}', flush=True)
        time.sleep(1)
    if ok:
        print(f'[Video] {backend}: NVENC probe passed; initialization pending', flush=True)
        return 'h264_nvenc'
    raise RuntimeError(f'NVENC unavailable; CPU fallback disabled, source RGB retained: {reason}')
