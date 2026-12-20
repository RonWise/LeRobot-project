"""Synchronous deadline and restart supervisor; never performs collision queries."""
import json,os,socket,subprocess,sys,time,threading,math
from pathlib import Path
from .protocol import send,receive,digest

class WorkerFailure(RuntimeError):
    def __init__(self,status,details):
        super().__init__(status);self.status=status;self.details=details

def validate_envelope(response,request,pid):
    for key in ['request_id','generation','context','payload_sha256']:
        if response.get(key)!=request[key]:raise ValueError('stale/mismatched response: '+key)
    if response.get('kind') not in ['result','error']:raise ValueError('invalid response kind')
    if response['kind']=='result' and (response.get('worker_pid')!=pid or response.get('cuda_initialized') is not False):raise ValueError('invalid worker identity/device')

class PlanningClient:
    def __init__(self,spec,out,timeout=5.,diagnostic=False,startup_timeout=20.):
        self._cancelled=threading.Event()
        self.spec=spec;self.spec_hash=digest(spec);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.spec_path=self.out/'worker_spec.json';self.spec_path.write_text(json.dumps(spec,indent=2)+'\n')
        self.timeout=float(timeout);self.startup_timeout=float(startup_timeout)
        if not math.isfinite(self.timeout) or self.timeout<=.5:raise ValueError('deadline must exceed reserved cleanup budget')
        self.diagnostic=diagnostic;self.generation=0;self.sequence=0
        self.process=None;self.sock=None;self.ready=None;self.events=[];self.log=(self.out/'requests.jsonl').open('a',buffering=1)
        self._launch()
        try:self._ensure_ready(time.monotonic()+startup_timeout)
        except Exception:
            self.close();raise
    def event(self,kind,**values):
        record={'event':kind,'monotonic':time.monotonic(),'generation':self.generation,**values};self.events.append(record);self.log.write(json.dumps(record,allow_nan=False)+'\n');self.log.flush()
    def _launch(self):
        if self._cancelled.is_set():raise RuntimeError("planning worker cancelled")
        if self.process is not None:raise RuntimeError('prior worker must be reaped before replacement')
        self.generation+=1;parent,child=socket.socketpair();self.sock=parent;self.ready=None
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
        # Independent CPU processes, no nested BLAS/OpenMP oversubscription.
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            env[key]='1'
        args=[sys.executable,'-m','openreal2sim.simulation.maniskill.so101_pickplace.bounded.worker','--fd',str(child.fileno()),'--spec',str(self.spec_path),'--generation',str(self.generation)]
        if self.diagnostic:args.append('--diagnostic')
        try:
            with (self.out/f'worker_{self.generation:03d}.log').open('w') as log:
                self.process=subprocess.Popen(args,pass_fds=(child.fileno(),),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        finally:child.close()
        if self._cancelled.is_set():
            self.process.kill();self._kill();raise RuntimeError("planning worker cancelled")
        self.event('worker_started',pid=self.process.pid,command=args)
    def _ensure_ready(self,deadline):
        if self.ready is not None:return
        ready=receive(self.sock,deadline)
        if ready.get('kind')!='ready' or ready.get('generation')!=self.generation or ready.get('spec_sha256')!=self.spec_hash or ready.get('pid')!=self.process.pid or ready.get('cuda_initialized') is not False:raise ValueError('invalid worker ready handshake')
        self.ready=ready;self.event('worker_ready',**{k:v for k,v in ready.items() if k not in ['kind','generation']})
    def _kill(self):
        process=self.process
        if self.sock is not None:self.sock.close();self.sock=None
        if process is not None:
            if process.poll() is None:process.kill()
            # Never leave an old worker alive while starting a replacement.
            try:process.wait(timeout=.5)
            except subprocess.TimeoutExpired:raise RuntimeError('SIGKILL worker was not reaped within cleanup bound')
            self.event('worker_reaped',pid=process.pid,returncode=process.returncode)
        self.process=None;self.ready=None
    def prepare(self):
        """Recover a worker before accepting another timed planning request.

        Startup has its own finite budget, like initial construction. It cannot
        consume the following candidate's native/IPC budget or step simulation.
        """
        if self.process is not None and self.process.poll() is None and self.ready is not None:return 0.
        started=time.monotonic()
        if self.process is not None:self._kill()
        self.event('worker_recovery_begin',startup_timeout_s=self.startup_timeout)
        print(f'[Planner worker] recovery START; startup budget={self.startup_timeout:.1f}s',flush=True)
        try:
            self._launch();self._ensure_ready(started+self.startup_timeout-.5)
        except (TimeoutError,socket.timeout,EOFError,OSError,ValueError,RuntimeError) as exc:
            self._kill();elapsed=time.monotonic()-started
            self.event('worker_recovery_failed',elapsed_s=elapsed,error=str(exc))
            raise WorkerFailure('PlanningWorkerError',{'rpc_wall_s':0.,'worker_recovery_s':elapsed,'error':str(exc),'reaped':True}) from exc
        elapsed=time.monotonic()-started
        self.event('worker_recovery_complete',elapsed_s=elapsed)
        print(f'[Planner worker] recovery READY in {elapsed:.2f}s; next request has full {self.timeout:.1f}s budget',flush=True)
        return elapsed
    def request(self,payload,context):
        started=time.monotonic();deadline=started+self.timeout-.5;self.sequence+=1
        request={'request_id':self.sequence,'generation':self.generation,'context':context,'payload':payload}
        try:
            if self.process is None:self._launch()
            request.update(generation=self.generation,payload_sha256=digest(payload))
            self.event('request',request=request,timeout_s=self.timeout,native_and_ipc_budget_s=self.timeout-.5,cleanup_reserved_s=.5)
            self._ensure_ready(deadline);send(self.sock,request,deadline);response=receive(self.sock,deadline)
            validate_envelope(response,request,self.process.pid)
            if response['kind']=='error':raise RuntimeError(response['error'])
            # Include JSON decoding and validation in the request's wall-time decision.
            if time.monotonic()>deadline:raise TimeoutError('response completed after deadline')
        except (TimeoutError,socket.timeout) as exc:
            status='PlanningTimeout';error=str(exc)
        except (EOFError,OSError,ValueError,RuntimeError) as exc:
            status='PlanningWorkerError';error=str(exc)
        else:
            elapsed=time.monotonic()-started;response['rpc_wall_s']=elapsed;self.event('response',request_id=self.sequence,elapsed_s=elapsed,response=response);return response
        decision=time.monotonic()-started;self._kill();elapsed=time.monotonic()-started
        details={'request_id':self.sequence,'generation':request['generation'],'slot':payload['slot'],'context':context,'deadline_s':self.timeout,'native_and_ipc_budget_s':self.timeout-.5,'cleanup_reserved_s':.5,'decision_wall_s':decision,'rpc_wall_s':elapsed,'error':error,'reaped':True}
        self.event('rejected',status=status,**{k:v for k,v in details.items() if k!='generation'})
        # Next request starts a new worker; no retry of this request or its episode.
        raise WorkerFailure(status,details)
    def cancel(self):
        """May be called by coordinator; only owner closes socket/log and reaps."""
        self._cancelled.set()
        process=self.process
        if process is not None and process.poll() is None:
            try:process.kill()
            except ProcessLookupError:pass
    def close(self):
        if self.process is not None:self._kill()
        if not self.log.closed:self.log.close()
