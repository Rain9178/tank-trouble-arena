"""Normal key semantics: edge-trigger cannon and continuous gatling trigger."""
from dataclasses import asdict
import time
from src.arena import Action

STALE_SECONDS=.3
def keys_for(action,held,weapon=-1):
    desired=set()
    if action.move:desired.add('ArrowUp' if action.move>0 else 'ArrowDown')
    if action.turn:desired.add('ArrowRight' if action.turn>0 else 'ArrowLeft')
    if action.fire and (weapon==5 or 'Space' not in held):desired.add('Space')
    return desired


def release_turns(page,held):
    for key in ('ArrowLeft','ArrowRight'):
        if key in held:page.keyboard.up(key);held.discard(key)


def apply_keys(page,held,desired,turn_seconds=0,events=None,clock=time.monotonic):
    events=events if events is not None else []
    for k in sorted(held-desired):
        page.keyboard.up(k);events.append(dict(type='up',key=k,t=clock()))
    for k in sorted(desired-held):
        page.keyboard.down(k);events.append(dict(type='down',key=k,t=clock()))
    held=set(desired)
    if held&{'ArrowLeft','ArrowRight'}:
        page.wait_for_timeout(max(12,min(120,int(turn_seconds*1000))))
        for k in sorted(held&{'ArrowLeft','ArrowRight'}):
            page.keyboard.up(k);held.remove(k);events.append(dict(type='up',key=k,t=clock()))
    return held


def dispatch(page,held,action,weapon,turn_seconds,observed_at,clock=time.monotonic):
    stale=clock()-observed_at>STALE_SECONDS
    desired=set() if stale else keys_for(action,held,weapon)
    effective=Action(1 if 'ArrowUp' in desired else -1 if 'ArrowDown' in desired else 0,
                     1 if 'ArrowRight' in desired else -1 if 'ArrowLeft' in desired else 0,
                     'Space' in desired)
    events=[];applied_at=clock()
    result=apply_keys(page,held,desired,turn_seconds,events,clock)
    return result,dict(intent=asdict(action),effective_action=asdict(effective),events=events,
                       observed_at=observed_at,applied_at=applied_at,
                       suppression='stale' if stale else 'cannon-release' if action.fire and not effective.fire else None)
