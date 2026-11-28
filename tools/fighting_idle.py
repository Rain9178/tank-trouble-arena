"""Read-only worker check. This is not the unimplemented cross-project lock."""
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor


FIGHTING_PROCESS_FILTER = r"""
    $_.Name -match '^(ikemen_go|ikemen|mugen)(\.exe)?$' -or (
        $_.Name -match '^(python|pythonw|node)\.exe$' -and (
            $_.CommandLine -like '*AI-Fighting-Arena*' -or (
                $_.Name -match '^pythonw?\.exe$' -and (
                    $_.CommandLine -match '(?:^|\s)-m\s+"?arena\.nov0[56]_(?:trial|training)"?\s+"?(?:run|watch-hidden|watch|qualify|assess|benchmark)"?(?:\s|$)' -or
                    $_.CommandLine -match '(?:^|\s)-m\s+"?arena\.round4_commands"?\s+"?(?:continue|watch)"?(?:\s|$)'
                )
            )
        )
    )
"""


class FightingIdle:
    def __init__(self,memory_check=None):
        from tools.resource_budget import ResourceBudget
        self.checked=-100;self.idle=False;self.evidence={};self.memory_check=memory_check or ResourceBudget()

    def __call__(self):
        if time.monotonic()-self.checked<20:return self.idle
        self.checked=time.monotonic()
        if os.name!='nt':return False
        script = '@(Get-CimInstance Win32_Process | Where-Object {' + FIGHTING_PROCESS_FILTER + '}).Count'
        try:
            r=subprocess.run(['powershell.exe','-NoProfile','-Command',script],capture_output=True,text=True,
                             timeout=8,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
            count=int(r.stdout.strip());memory_ok=self.memory_check();self.idle=count==0 and memory_ok
            self.evidence=dict(observed_matching_workers=count,memory=self.memory_check.evidence,automatic_mutual_exclusion=False,scope='process snapshot only')
        except (OSError,ValueError,subprocess.SubprocessError):
            self.idle=False;self.evidence=dict(status='worker observation unavailable',automatic_mutual_exclusion=False)
        return self.idle

    def refresh(self):
        self.checked=-100
        return self()


class AsyncFightingIdle:
    """Check resources away from the input owner; one query, no stale backlog."""
    def __init__(self,query=None,initial=False,interval=20,timeout=9,clock=time.monotonic):
        self.query=query or FightingIdle();self.idle=bool(initial);self.interval=interval;self.timeout=timeout;self.clock=clock
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='tank-resource-check')
        self.pending=None;self.started=None;self.next=clock()+interval

    def __call__(self):
        now=self.clock()
        if self.pending is not None:
            if self.pending.done():
                try:self.idle=bool(self.pending.result())
                except Exception:self.idle=False
                self.pending=None;self.next=now+self.interval
            elif now-self.started>self.timeout:self.idle=False
        if self.pending is None and now>=self.next and self.idle:
            self.started=now;self.pending=self.executor.submit(self.query)
        return self.idle

    @property
    def evidence(self):
        return dict(getattr(self.query,'evidence',{}),monitor='asynchronous',last_idle=self.idle,query_pending=self.pending is not None)

    def close(self):self.executor.shutdown(wait=True,cancel_futures=True)
