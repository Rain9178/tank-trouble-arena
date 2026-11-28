"""Simulation of the same finite turn pulses used by the keyboard adapter."""
from src.arena import Action


def step_with_pulses(world,actions,turn_seconds,period=.15):
    cuts=sorted({0.,period,*[min(period,max(0,t)) for t in turn_seconds]})
    for start,end in zip(cuts,cuts[1:]):
        pair=[Action(a.move,a.turn if start+1e-9<turn_seconds[i] else 0,a.fire and start==0) for i,a in enumerate(actions)]
        world.step(pair,end-start)
