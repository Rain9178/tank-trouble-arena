"""Verify a rare neural danger prediction before changing a movement."""
from copy import copy
import math
import numpy as np

from src.neural.features import MOVES
from src.neural.threat_model import THREAT_HORIZON


LANE_STATE=(
    'walls','positions','angles','velocity','angular','alive','time','finish','done','outcome','censored',
    'bullets','bullet_velocity','active','deadly','age','owners','previous_fire','layout_ids','nav_goal','goal_time',
)


def choose(logits, risk, confirm):
    original = int(np.argmax(logits))
    if risk[original % 9] < .35:
        return original
    alternatives = np.flatnonzero(risk <= min(.18, risk[original % 9] - .2))
    if not len(alternatives):
        return original
    # Retain the network's fire decision; rank safer movements by its own logits.
    candidates = alternatives + (9 if original >= 9 else 0)
    best = int(candidates[np.argmax(logits[candidates])])
    return best if confirm(original,best) == (True, False) else original


def referee_path(arena,lane,side,action,seconds,opponent_control=0):
    """Run fixed short inputs in an isolated copy of the current referee lane."""
    shadow=copy(arena)
    shadow.batch=1
    shadow.trace_hits=False
    for field in LANE_STATE:
        setattr(shadow,field,getattr(arena,field)[lane:lane+1].copy())
    controls=np.zeros((1,2),dtype=np.int64)
    controls[0,1-side]=opponent_control
    held=MOVES.index((MOVES[action%9][0],0))
    for tick in range(round(seconds/.05)):
        controls[0,side]=action if tick==0 else held
        shadow.step(controls,return_observation=False)
        if not shadow.alive[0,side] or shadow.done[0]:
            break
    return bool(shadow.alive[0,side]),bool(shadow.alive[0,1-side])


def confirm_headless(arena,lane,side,proposed,replacement):
    return tuple(not referee_path(arena,lane,side,action,THREAT_HORIZON)[0]
                 for action in (proposed,replacement))


def aimed_close(origin,angle,target):
    dx,dy=target[0]-origin[0],target[1]-origin[1]
    sine,cosine=math.sin(angle),math.cos(angle)
    return 2.9<=sine*dx-cosine*dy<=8.5 and abs(cosine*dx+sine*dy)<=1.15


def confirm_close_shot(arena,lane,side,action):
    """Add a cannon tap only for an immediate extra hit in both short forecasts."""
    if (action>=9 or arena.previous_fire[lane,side] or not arena.alive[lane].all()
            or arena.active[lane,5*side:5*(side+1)].all()):
        return action
    angle=float(arena.angles[lane,side])
    if not aimed_close(arena.positions[lane,side],angle,arena.positions[lane,1-side]):
        return action
    foe=float(arena.angles[lane,1-side])
    vx,vy=arena.velocity[lane,1-side]
    speed=math.sin(foe)*vx-math.cos(foe)*vy
    movements=(0,MOVES.index((1 if speed>0 else -1,0))) if abs(speed)>2. else (0,)
    for plan in movements:
        if not referee_path(arena,lane,side,action,.45,plan)[1]:
            return action
        if referee_path(arena,lane,side,action+9,.45,plan)!=(True,False):
            return action
    return action+9


def confirm_official(reader,snapshot,proposed,replacement,*,held=()):
    from tools.official_ai.observation import validate_snapshot

    if not validate_snapshot(snapshot) or not reader:
        return None
    moves = [MOVES[i%9] for i in (proposed,replacement)]
    choices = [dict(move=move, turn=turn, turn_seconds=.03 if turn else 0.) for move, turn in moves]
    result = reader.forecast(snapshot['own_id'],choices,horizon=THREAT_HORIZON,
                             own_fire=bool(proposed>=9 and 'Space' not in held))
    if (not result or result.get('test_only') or result.get('live_unchanged') is not True
            or result.get('round_id') != snapshot['round_id']):
        return None
    outcomes = {(row['move'], row['turn']): row.get('dead') for row in result.get('predictions', [])}
    return tuple(outcomes.get(move) for move in moves)


def confirm_official_close_shot(reader,snapshot,action,*,held=()):
    from tools.official_ai.observation import validate_snapshot
    from tools.official_ai.quick_shot import probe_kill

    if (not reader or action.fire or 'Space' in held or not validate_snapshot(snapshot)
            or len(snapshot['tanks'])!=2):
        return action
    own=next(tank for tank in snapshot['tanks'] if tank['id']==snapshot['own_id'])
    other=next(tank for tank in snapshot['tanks'] if tank['id']!=own['id'])
    if not aimed_close((own['x'],own['y']),own['angle'],(other['x'],other['y'])):
        return action
    option=dict(move=action.move,turn=action.turn,turn_seconds=.03 if action.turn else 0.)
    proposed,_,_=probe_kill(reader,snapshot,action,[option],None,.45,1.,held=held,require_new_shot=True)
    return proposed
