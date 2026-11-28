"""Strict certificates for a short same-engine kill probe; no controls here."""
from .observation import validate_snapshot,VERSION
import math
from src.arena import Action
from .oracle import fire_candidates,fresh_standard_shot_clear


def certified_kill(result,snapshot,action,*,require_new_shot=False):
    if not validate_snapshot(snapshot) or len(snapshot['tanks'])!=2:return False
    if not result or result.get('version')!=VERSION or result.get('round_id')!=snapshot['round_id'] or not result.get('live_unchanged') or result.get('test_only') or not result.get('own_shot_tested'):return False
    predictions=result.get('predictions',[])
    if len(predictions)!=1:return False
    p=predictions[0]
    if (p.get('move'),p.get('turn'))!=(action.move,action.turn) or p.get('dead',True):return False
    own=snapshot['own_id'];enemy=next(t['id'] for t in snapshot['tanks'] if t['id']!=own)
    hypotheses=p.get('hypotheses',[])
    if result.get('forecast_scenarios') not in (1,2) or len(hypotheses)!=result['forecast_scenarios']:return False
    return all(not h.get('dead',True) and enemy in h.get('killed',[]) and own not in h.get('killed',[])
               and (not require_new_shot or enemy in h.get('own_shot_killed',[])) for h in hypotheses)


def probe_kill(reader,snapshot,selected,choices,goal,horizon,confidence,held=(),threshold=.35,*,require_new_shot=False):
    """Return a changed action only when the same action includes its proved shot.

    This helper is experimental and is not wired into the frozen controller.
    Choices may contain up to three pre-ranked roots; each gets its own proof.
    """
    info=dict(accepted=False,attempts=0,confidence=float(confidence))
    if selected.fire or confidence<threshold or not validate_snapshot(snapshot) or len(snapshot['tanks'])!=2 or 'Space' in held:return selected,None,info
    me=next(t for t in snapshot['tanks'] if t['id']==snapshot['own_id']);foe=next(t for t in snapshot['tanks'] if t['id']!=snapshot['own_id'])
    if me.get('locked') or snapshot.get('upgrades') or sum(p['owner']==me['id'] for p in snapshot['projectiles'])>=5 or not fresh_standard_shot_clear(snapshot):return selected,None,info
    dx,dy=foe['x']-me['x'],foe['y']-me['y'];heading=math.atan2(dx,-dy)
    if math.hypot(dx,dy)>13 or abs((heading-me['angle']+math.pi)%(2*math.pi)-math.pi)>.25:return selected,None,info
    for choice in choices[:3]:
        result=reader.forecast(me['id'],[choice],goal,horizon=horizon,enemy_fire=fire_candidates(snapshot),own_fire=True);info['attempts']+=1
        action=Action(choice['move'],choice['turn'],True)
        if certified_kill(result,snapshot,action,require_new_shot=require_new_shot):info['accepted']=True;return action,result,info
        if not result or result.get('round_id')!=snapshot['round_id'] or not result.get('live_unchanged') or result.get('test_only'):break
    return selected,None,info
