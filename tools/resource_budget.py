"""Observe available physical memory; never change Windows memory settings."""
import ctypes
import os
BROWSER_START_FREE_GIB=4.


def physical_memory():
    if os.name!='nt':raise OSError('Windows memory observation unavailable')
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(name,ctypes.c_ulonglong) for name in ('total','free','page_total','page_free','virtual_total','virtual_free','extended_free')]
    state=Status();state.length=ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):raise OSError('memory observation failed')
    return dict(total_bytes=int(state.total),free_bytes=int(state.free))


class ResourceBudget:
    def __init__(self,min_free_gib=3,query=None):
        self.query=query or physical_memory;self.minimum=int(min_free_gib*2**30);self.evidence={}

    def __call__(self):
        try:
            observed=self.query();free=int(observed['free_bytes']);total=int(observed['total_bytes'])
            if not 0<=free<=total:raise ValueError('invalid memory observation')
            allowed=free>=self.minimum
            self.evidence=dict(observed,minimum_free_bytes=self.minimum,reason='available' if allowed else 'low_memory')
            return allowed
        except (OSError,ValueError,TypeError,KeyError):
            self.evidence=dict(reason='memory_observation_unavailable');return False

