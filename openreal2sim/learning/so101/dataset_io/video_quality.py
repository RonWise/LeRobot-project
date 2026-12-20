"""Qualified native v0.4.4 export profile; official queues/writer remain intact.

The pinned API ignores NVENC GOP/preset and has no create-time pixel format.
Scope these options to our writer, including its encoder threads; leave the
installed library unchanged. The lock serializes contexts within one process.
"""
from contextlib import contextmanager
from threading import RLock

PROFILE = dict(id='h264_444_q18_g20_v1', pix_fmt='yuv444p', quality=18,
               gop=20, b_frames=0, nvenc_preset='p4', lossless_rgb=False)
_LOCK = RLock()


@contextmanager
def native_quality(api=None):
    if api is None:
        from lerobot.datasets import video_utils as api
    with _LOCK:
        original = api._get_codec_options
        def options(vcodec, g=2, crf=30, preset=None):
            if vcodec == 'h264_nvenc':
                return dict(rc='constqp', qp='18', preset='p4', g='20', bf='0', profile='high444p')
            if vcodec in ('h264', 'libx264'):
                return dict(crf='18', preset='veryfast', g='20', bf='0', profile='high444')
            return original(vcodec, g, crf, preset)
        api._get_codec_options = options
        try:
            yield
        finally:
            api._get_codec_options = original


def configure_encoder(dataset):
    encoder = dataset._streaming_encoder
    if encoder is None or encoder._episode_active or encoder._threads:
        raise ValueError('Cannot configure an absent or active streaming encoder')
    if encoder.vcodec not in ('h264_nvenc', 'h264', 'libx264'):
        raise ValueError('Unqualified codec for 4:4:4 dataset export: '+encoder.vcodec)
    encoder.pix_fmt = PROFILE['pix_fmt']
    encoder.g = PROFILE['gop']
    encoder.crf = PROFILE['quality']
