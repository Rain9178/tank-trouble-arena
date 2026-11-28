"""Asynchronous local-agent adapter; the keyboard owner never waits for inference."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import sys
import time
from src.arena import Action
from .agent_protocol import AgentProcess
from .observation import validate_snapshot

ROOT=Path(__file__).resolve().parents[2]


class ExternalPolicy:
    def __init__(self,config_path,clock=time.monotonic,startup_timeout=10):
        self.path=ROOT/Path(config_path);raw=self.path.read_bytes();self.config_bytes=raw;config=json.loads(raw)
        command=config.get('command')
        if not isinstance(command,list) or not command:raise ValueError('local agent requires a command argument list')
        timeout=float(config.get('timeout_ms',150))/1000
        if not 0<timeout<=.2:raise ValueError('live agent timeout_ms must be within1–200; actions expire after250ms')
        command=list(command)
        if command[0]=='$PYTHON':
            executable=Path(sys.executable);command[0]=str(executable.with_name('python.exe') if executable.name.lower()=='pythonw.exe' else executable)
        self.agent=AgentProcess(command,timeout=timeout,startup_timeout=startup_timeout,cwd=ROOT)
        self.sha256=hashlib.sha256(raw).hexdigest();self.clock=clock
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='tank-local-agent')
        self.pending=None;self.latest=None;self.epoch=0;self.bound=None;self.last={};self.failure=None;self.transient=None

    def _request(self,state,stamp,epoch):
        action=self.agent.act(state)
        own=next(t for t in state['tanks'] if t['id']==state['own_id'])
        return dict(action=action,stamp=stamp,epoch=epoch,round_id=state['round_id'],own_id=state['own_id'],
                    roster=tuple(sorted((t['id'],t.get('weapon')) for t in state['tanks'])),weapon=own.get('weapon'),fired=False,info=deepcopy(self.agent.last))

    def step(self,reader,state,held=()):
        now=self.clock();valid=validate_snapshot(state,allow_special=True)
        key=(state['round_id'],state['own_id']) if valid else None
        if key!=self.bound or not valid:self.epoch+=1;self.bound=key;self.latest=None
        if self.pending is not None and self.pending.done():
            packet=self.pending.result();self.pending=None
            if packet['info'].get('status')=='invalid_observation':self.transient=packet['info'];self.latest=None
            elif packet['info'].get('status')!='ok':self.failure=packet['info'];self.latest=None
            elif packet['epoch']==self.epoch and key==(packet['round_id'],packet['own_id']):self.latest=packet;self.transient=None
        if valid and self.pending is None and not self.agent.closed and self.failure is None:
            self.pending=self.executor.submit(self._request,deepcopy(state),now,self.epoch)
        self.last=dict(variant='external',pipeline='external-stdio',controller_version='external-stdio-v1',physics_shield=False,
                       agent_config_sha256=self.sha256,agent=self.agent.info,external=self.failure or self.transient or {'status':'awaiting'},
                       suspended=not valid or self.failure is not None,turn_seconds=.03)
        packet=self.latest
        if not valid or packet is None:return Action()
        self.last['external']=dict(packet['info'],round_id=packet['round_id'],reused=packet.get('applied',False))
        if now-packet['stamp']>.25:
            self.last['external']['status']='stale_response';self.last['suspended']=True;return Action()
        roster=tuple(sorted((t['id'],t.get('weapon')) for t in state['tanks']))
        if roster!=packet['roster']:
            self.last['external']['status']='roster_changed';self.last['suspended']=True;return Action()
        action=packet['action'];fire=action.fire and (packet['weapon']==5 or not packet['fired'])
        if fire:packet['fired']=True
        packet['applied']=True;self.last['external']['applied']=True
        self.last['strategy_age_ms']=(now-packet['stamp'])*1000
        return Action(action.move,action.turn,fire)

    def provenance(self):
        return dict(variant='external',pipeline='external-stdio',physics_shield=False,physics_scope='none',model_sha256=None,
                    model_sha256_claimed=self.agent.info.get('model_sha256'),agent=self.agent.info,agent_config_sha256=self.sha256,
                    agent_config_path=str(self.path),identity_verification='agent declaration only; not globally verified')

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True);self.agent.close()
