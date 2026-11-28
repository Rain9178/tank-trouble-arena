"""Safety veto for isolated same-engine forecasts; never a game-state writer."""
from src.arena import Action
from .observation import validate_snapshot
from src.strong.model import World
import math


def fire_candidates(snapshot):
    if not validate_snapshot(snapshot):return []
    return [t['id'] for t in snapshot['tanks'] if t['id']!=snapshot['own_id'] and t.get('weapon')==-1 and not t.get('locked')
            and sum(p['owner']==t['id'] for p in snapshot['projectiles'])<5]


def fresh_standard_shot_clear(snapshot):
    me=next((t for t in snapshot['tanks'] if t['id']==snapshot['own_id']),None)
    if me is None:return False
    x=me['x']+math.sin(me['angle'])*2.5;y=me['y']-math.cos(me['angle'])*2.5
    for polygon in snapshot['walls']:
        xs,ys=zip(*polygon)
        if min(xs)-.30<=x<=max(xs)+.30 and min(ys)-.30<=y<=max(ys)+.30:return False
    return True


def choose_safe(intended,result,round_id=None):
    if not result or not result.get('live_unchanged') or result.get('test_only'):return Action()
    if round_id is not None and result.get('round_id')!=round_id:return Action()
    choices=result.get('predictions',[])
    current=next((p for p in choices if (p['move'],p['turn'])==(intended.move,intended.turn)),None)
    if current is None:return Action()
    if not current['dead']:return intended
    safe=[p for p in choices if not p['dead']]
    if not safe:
        if not choices:return Action()
        best=max(choices,key=lambda p:(p.get('survival_seconds',0),p.get('progress',0)))
        return Action(best['move'],best['turn'],False)
    best=max(safe,key=lambda p:p.get('progress',0))
    return Action(best['move'],best['turn'],False)


def choose_reflex(intended,result,steering=None,round_id=None,weights=None):
    if not result or not result.get('live_unchanged') or result.get('test_only') or (round_id is not None and result.get('round_id')!=round_id):return Action()
    choices=result.get('predictions',[])
    if not choices:return Action()
    if not all('clearance' in p and 'angle' in p for p in choices):return choose_safe(intended,result,round_id)
    safe=[p for p in choices if not p['dead']]
    if not safe:return choose_safe(intended,result,round_id)
    w=dict(progress=2.,clearance=2.2,aim=1.8);w.update(weights or {})
    def score(p):
        heading=abs((steering-p['angle']+math.pi)%(2*math.pi)-math.pi) if steering is not None else 0
        prior=.05 if (p['move'],p['turn'])==(intended.move,intended.turn) else 0
        return p.get('progress',0)*w['progress']+min(8,p['clearance'])*w['clearance']-heading*w['aim']-.05*abs(p['turn'])+prior
    best=max(safe,key=score)
    return Action(best['move'],best['turn'],intended.fire)


def decide_with_oracle(reader,policy,snapshot,enabled=True):
    action=policy.decide(snapshot)
    if enabled and validate_snapshot(snapshot):
        world=World.from_snapshot(snapshot);me=next(t for t in world.tanks if t.id==snapshot['own_id'])
        duration=lambda a:(.12 if a.turn else 0) if len(world.tanks)==1 else policy.planner.turn_duration(a,me)
        choices=[dict(move=m,turn=t,turn_seconds=duration(Action(m,t))) for m in (0,1,-1) for t in (0,-1,1)]
        forecast=reader.forecast(snapshot['own_id'],choices,policy.last.get('goal'),enemy_fire=fire_candidates(snapshot))
        corrected=choose_safe(action,forecast,round_id=snapshot['round_id'])
        policy.last['physics_oracle']=forecast
        policy.last['oracle_veto']=corrected!=action
        if corrected!=action:policy.last['turn_seconds']=duration(corrected)
        action=corrected
    return action
