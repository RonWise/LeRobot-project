"""Bounded parallel all-frame validation; only the coordinator reports/checks jobs.

Each decoder owns its container. CPU threads are explicit to avoid nested decoder
oversubscription. No frames/PTS checks are sampled or omitted. The surrounding
job supervisor remains responsible for terminating a stuck native decoder.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import math
import os
import threading
import time


def _positive(value, env, default):
    value=int(os.environ.get(env,str(default))) if value is None else value
    if isinstance(value,bool) or not isinstance(value,int) or value<1:
        raise ValueError(env+' must be a positive integer')
    return value


def validation_workers(workers=None, *, default=4):
    return _positive(workers, 'SO101_VALIDATION_WORKERS', default)


def validate_videos(video_counts, *, fps, report, check, workers=None, decoder_threads=None):
    workers=validation_workers(workers)
    decoder_threads=_positive(decoder_threads,'SO101_VALIDATION_DECODER_THREADS',1)
    if not math.isfinite(fps) or fps<=0:raise ValueError('Invalid validation FPS')
    items=list(video_counts.items())
    if any(isinstance(n,bool) or not isinstance(n,int) or n<1 for _,n in items):
        raise ValueError('Expected positive video frame counts')
    if not items:return []
    workers=min(workers,len(items));stop=threading.Event();lock=threading.Lock()
    counters=[0]*len(items);results=[None]*len(items);pending={};next_index=0;completed=0
    def decode(index):
        import av
        path,expected=items[index];count=0
        with av.open(str(path)) as container:
            container.streams.video[0].thread_count=decoder_threads
            for frame in container.decode(video=0):
                if stop.is_set():return None
                timestamp=None if frame.pts is None else float(frame.pts*frame.time_base)
                if timestamp is None or not math.isfinite(timestamp) or abs(timestamp-count/fps)>=1e-4:
                    raise ValueError(f'Video timestamp mismatch: {path}, frame {count}')
                count+=1
                if count>expected:raise ValueError(f'Video frame count mismatch: {path}: > {expected}')
                if count%200==0:
                    with lock:counters[index]=count
        if count!=expected:raise ValueError(f'Video frame count mismatch: {path}: {count} != {expected}')
        with lock:counters[index]=count
        return dict(video=str(path),frames=count)
    def progress():
        with lock:decoded=sum(counters)
        report('validate_video',check='all_video_timestamps',workers=workers,decoder_threads=decoder_threads,
               videos=len(items),active_videos=len(pending),completed_videos=completed,
               decoded_frames=decoded,frames=sum(n for _,n in items))
    check();pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='so101-validate')
    try:
        progress();last_report=time.monotonic()
        while completed<len(items):
            check()
            while len(pending)<workers and next_index<len(items):
                pending[pool.submit(decode,next_index)]=next_index;next_index+=1
            done,_=wait(pending,timeout=.1,return_when=FIRST_COMPLETED)
            # Inspect all completed failures before submitting another file.
            for future in done:future.result()
            for future in done:
                index=pending.pop(future);results[index]=future.result();completed+=1
            if done or time.monotonic()-last_report>=1:
                progress();last_report=time.monotonic()
        check()
        return results
    finally:
        stop.set()
        for future in pending:future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)
