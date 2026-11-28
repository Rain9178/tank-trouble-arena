"""One absolute deadline/stop signal shared by startup and play."""
import time


class RunBudget:
    def __init__(self,deadline=None,stop=None,clock=time.time):
        self.deadline=deadline;self.stop=stop;self.clock=clock

    def check(self):
        if self.stop and self.stop():raise InterruptedError('requested stop')
        if self.deadline is not None and self.clock()>=self.deadline:raise TimeoutError('run deadline')

    def remaining(self):
        return float('inf') if self.deadline is None else max(0,self.deadline-self.clock())

    def timeout_ms(self,maximum):
        self.check();return max(1,min(int(maximum),int(self.remaining()*1000) if self.deadline is not None else int(maximum)))

    def pause(self,page,milliseconds):
        page.wait_for_timeout(self.timeout_ms(milliseconds));self.check()
