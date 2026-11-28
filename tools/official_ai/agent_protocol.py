"""Bounded local JSONL agent transport. This is not an execution sandbox."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue,Empty,Full
import json
import os
import subprocess
import threading
import time
from src.arena import Action

PROTOCOL='tta-agent-v1'
MAX_REPLY=65536
MAX_REQUEST=1024*1024


class InvalidRequest(ValueError):pass


def encode_message(message,limit):
    minimum=0
    def inspect(value,depth=0):
        nonlocal minimum
        if depth>64:raise InvalidRequest('message nesting limit')
        if isinstance(value,str):minimum+=len(value)+2
        elif isinstance(value,dict):
            minimum+=2
            for key,item in value.items():
                if not isinstance(key,str):raise InvalidRequest('message keys must be strings')
                inspect(key,depth+1);inspect(item,depth+1)
        elif isinstance(value,(list,tuple)):
            minimum+=2
            for item in value:inspect(item,depth+1)
        elif value is None or isinstance(value,(bool,int,float)):minimum+=1
        else:raise InvalidRequest('unsupported message value')
        if minimum>limit:raise InvalidRequest('message byte limit')
    inspect(message);output=bytearray()
    try:
        for chunk in json.JSONEncoder(ensure_ascii=False,allow_nan=False,separators=(',',':')).iterencode(message):
            if len(chunk)>limit-len(output):raise InvalidRequest('message byte limit')
            piece=chunk.encode('utf8')
            if len(output)+len(piece)>limit:raise InvalidRequest('message byte limit')
            output.extend(piece)
    except (ValueError,TypeError,RecursionError) as exc:raise InvalidRequest(str(exc)) from exc
    return bytes(output)


def _constant(value):raise ValueError('non-finite JSON constant')


class AgentProcess:
    def __init__(self,command,timeout=.15,startup_timeout=10,cwd=None):
        if not isinstance(command,(tuple,list)) or not command or not all(isinstance(v,str) and v for v in command):raise ValueError('agent command must be an argument list')
        if not 0<timeout<=2 or not 0<startup_timeout<=30:raise ValueError('invalid agent time budget')
        self.timeout=timeout;self.sequence=0;self.closed=False;self.failure=None;self.last={};self.info={}
        self.incoming=Queue(maxsize=1);self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='tank-agent-exchange')
        self.process=subprocess.Popen(command,cwd=cwd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                      bufsize=0,shell=False,
                                      creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        self.reader=threading.Thread(target=self._read,daemon=True,name='tank-agent-output');self.reader.start()
        try:
            message=self.executor.submit(self._exchange,dict(protocol=PROTOCOL,type='hello'),startup_timeout).result(timeout=startup_timeout)
            if message.get('protocol')!=PROTOCOL or message.get('type')!='hello':raise ValueError('invalid agent handshake')
            for key in ('name','version'):
                if not isinstance(message.get(key),str) or not 0<len(message[key])<=80:raise ValueError('invalid agent identity')
            self.info={key:message.get(key) for key in ('name','version','model_sha256')};self.last=dict(status='ready',agent=self.info)
        except Exception:
            self.close(force=True);raise

    def _read(self):
        try:
            while True:
                line=self.process.stdout.readline(MAX_REPLY+1)
                if not line:self.failure='agent output closed';break
                if len(line)>MAX_REPLY or not line.endswith(b'\n'):self.failure='oversized or unterminated reply';break
                try:self.incoming.put_nowait(line)
                except Full:self.failure='unsolicited output backlog';break
        except (OSError,ValueError):self.failure='agent output unavailable'
        finally:
            try:self.incoming.put_nowait(None)
            except Full:pass

    def _exchange(self,message,timeout):
        payload=memoryview(encode_message(message,MAX_REQUEST-1)+b'\n')
        while payload:
            sent=self.process.stdin.write(payload)
            if not sent:raise OSError('agent input closed')
            payload=payload[sent:]
        self.process.stdin.flush()
        try:line=self.incoming.get(timeout=timeout)
        except Empty:raise TimeoutError('agent response deadline')
        if line is None:raise ValueError(self.failure or 'agent output unavailable')
        result=json.loads(line,parse_constant=_constant)
        if not isinstance(result,dict):raise ValueError('agent response must be an object')
        return result

    def act(self,snapshot):
        if self.closed:return Action()
        if not isinstance(snapshot,dict) or not isinstance(snapshot.get('round_id'),str) or not 0<len(snapshot['round_id'])<=128:
            self.last=dict(status='invalid_observation',agent=self.info);return Action()
        self.sequence+=1;started=time.monotonic();round_id=snapshot.get('round_id')
        request=dict(protocol=PROTOCOL,type='observation',seq=self.sequence,round_id=round_id,budget_ms=int(self.timeout*1000),snapshot=snapshot)
        try:
            reply=self.executor.submit(self._exchange,request,self.timeout).result(timeout=self.timeout)
            if (reply.get('protocol')!=PROTOCOL or reply.get('type')!='action' or type(reply.get('seq')) is not int or reply['seq']!=self.sequence or reply.get('round_id')!=round_id):raise ValueError('agent reply does not match current request')
            action=reply.get('action',{})
            if (not isinstance(action,dict) or any(type(action.get(k)) is not int or action[k] not in (-1,0,1) for k in ('move','turn')) or type(action.get('fire')) is not bool):raise ValueError('invalid agent action')
            self.last=dict(status='ok',seq=self.sequence,latency_ms=(time.monotonic()-started)*1000,agent=self.info)
            return Action(action['move'],action['turn'],action['fire'])
        except TimeoutError:
            self.last=dict(status='timeout',seq=self.sequence,agent=self.info);self.close(force=True);return Action()
        except InvalidRequest:
            self.last=dict(status='invalid_observation',seq=self.sequence,agent=self.info);return Action()
        except (OSError,ValueError,KeyError,TypeError):
            self.last=dict(status='invalid_response',seq=self.sequence,agent=self.info);self.close(force=True);return Action()

    def close(self,force=False):
        if self.closed:return
        self.closed=True
        if force and self.process.poll() is None:self.process.terminate()
        if not force:
            try:self.process.stdin.close()
            except (OSError,ValueError):pass
        try:self.process.wait(timeout=.4)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:self.process.wait(timeout=.4)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=1)
        self.executor.shutdown(wait=False,cancel_futures=True)
        self.reader.join(timeout=.3)
        for stream in (self.process.stdin,self.process.stdout):
            try:stream.close()
            except (OSError,ValueError):pass
