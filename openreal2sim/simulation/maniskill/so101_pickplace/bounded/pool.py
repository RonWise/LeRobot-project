"""CPU-only RPC pool. map() is a barrier and returns canonical input order.

Each supervisor owns one independent native subprocess for the entire barrier.
Threads receive JSON snapshots only; simulation and FSM stay on the caller.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import threading
import time

from .client import PlanningClient, WorkerFailure


@dataclass
class PoolOutcome:
    response: object = None
    failure: object = None
    worker_index: int = -1
    queue_wait_s: float = 0.
    recovery_s: float = 0.


class PlanningPool:
    def __init__(self, spec, out, timeout=5., workers=8, diagnostic=False,
                 client_factory=PlanningClient):
        if isinstance(workers, bool) or int(workers)!=workers or workers<1:
            raise ValueError('planning_workers must be a positive integer')
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.owner=threading.get_ident();self.closed=False;self.stopping=threading.Event()
        self.clients=[];self.barrier_sequence=0;self.barrier_wall_s=0.;self.startup_s=0.
        self.log=(self.out/'barriers.jsonl').open('a',buffering=1)
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='so101-rpc')
        started=time.perf_counter()
        futures=[self.executor.submit(client_factory,spec,self.out/f'worker_{i:03d}',timeout,diagnostic=diagnostic)
                 for i in range(workers)]
        try:
            # Gather every successfully started child even when one startup fails.
            wait(futures)
            self.clients=[f.result() for f in futures if f.exception() is None]
            for f in futures:f.result()
            self.ready=self.clients[0].ready
            if any(c.ready['model']!=self.ready['model'] for c in self.clients):
                raise ValueError('planning workers disagree about model/limits')
            self.startup_s=time.perf_counter()-started
            self.event('pool_ready',workers=workers,startup_s=self.startup_s)
            print(f'[Planner pool] READY workers={workers} startup={self.startup_s:.2f}s; synchronous GPU barrier',flush=True)
        except BaseException:
            wait(futures)
            self.clients=[f.result() for f in futures if not f.cancelled() and f.exception() is None]
            self.close()
            raise

    @property
    def events(self):
        return [event for client in self.clients for event in client.events]

    def event(self,kind,**values):
        self.log.write(json.dumps(dict(event=kind,monotonic=time.monotonic(),**values),allow_nan=False)+'\n')

    def _progress(self, **values):
        path=self.out/'progress.json';tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(pid=os.getpid(),updated_at=time.time(),**values),indent=2)+'\n');tmp.replace(path)

    def map(self, jobs):
        if self.closed or threading.get_ident()!=self.owner:
            raise RuntimeError('pool must be open and called by its coordinator thread')
        # Freeze caller-owned lists and payloads before any concurrent work.
        jobs=json.loads(json.dumps(jobs,allow_nan=False))
        if not jobs:return []
        self.barrier_sequence+=1;bid=self.barrier_sequence
        pending=queue.Queue()
        for index,job in enumerate(jobs):pending.put((index,job))
        results=[None]*len(jobs);started=time.perf_counter()
        self.event('barrier_started',barrier_id=bid,requests=len(jobs))
        print(f'[Planner barrier {bid}] START requests={len(jobs)} workers={len(self.clients)}; physics paused',flush=True)
        def work(worker_index):
            client=self.clients[worker_index]
            while not self.stopping.is_set():
                try:index,job=pending.get_nowait()
                except queue.Empty:return
                row=PoolOutcome(worker_index=worker_index,queue_wait_s=time.perf_counter()-started)
                try:
                    row.recovery_s=client.prepare()
                    row.response=client.request(job['payload'],job['context'])
                except WorkerFailure as exc:
                    row.failure=exc
                results[index]=row
        futures=[self.executor.submit(work,i) for i in range(len(self.clients))]
        last_report=0.
        try:
            remaining=set(futures)
            while remaining:
                done,remaining=wait(remaining,timeout=.2)
                for future in done:future.result()
                now=time.perf_counter();finished=sum(row is not None for row in results)
                if now-last_report>=2. or not remaining:
                    self._progress(status='planning' if remaining else 'ready',barrier_id=bid,
                        requests=len(jobs),completed=finished,workers=len(self.clients),wall_s=now-started)
                    if remaining:print(f'[Planner barrier {bid}] {finished}/{len(jobs)} elapsed={now-started:.1f}s; physics paused',flush=True)
                    last_report=now
            if any(row is None for row in results):raise RuntimeError('incomplete planning barrier')
            elapsed=time.perf_counter()-started;self.barrier_wall_s+=elapsed
            failures=sum(row.failure is not None for row in results)
            self.event('barrier_complete',barrier_id=bid,requests=len(jobs),failures=failures,wall_s=elapsed)
            print(f'[Planner barrier {bid}] DONE {len(jobs)}/{len(jobs)} controlled_failures={failures} wall={elapsed:.2f}s',flush=True)
            return results
        except BaseException:
            self._progress(status='aborted',barrier_id=bid,requests=len(jobs),
                completed=sum(row is not None for row in results),wall_s=time.perf_counter()-started)
            self.close()
            raise

    def close(self):
        if self.closed:return
        self.closed=True;self.stopping.set()
        # Signal only: the owning RPC thread reaps/finishes its client first.
        for client in self.clients:client.cancel()
        self.executor.shutdown(wait=True)
        for client in self.clients:client.close()
        self.log.close()
