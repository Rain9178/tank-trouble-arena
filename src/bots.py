"""Simple public-state controllers; no access to future state or other controller."""
import math
from .arena import Action
from .botgeom import line_clear, waypoint, bank_angle

def act(name, obs, side):
    if name not in ('simple','geometry','escape'): raise ValueError('unknown controller')
    me=obs['tanks'][side]; enemy=obs['tanks'][1-side]
    dx=enemy['x']-me['x']; dy=enemy['y']-me['y']; d=math.hypot(dx,dy)
    desired=math.atan2(dy,dx); error=(desired-me['angle']+math.pi)%(2*math.pi)-math.pi
    turn=1 if error>0.055 else -1 if error< -0.055 else 0
    move=1 if d>100 else 0
    fire=abs(error)<0.11
    if name in ('geometry','escape'):
        # Avoid an approaching visible projectile, with no privileged information.
        for b in obs['bullets']:
            rx=me['x']-b['x']; ry=me['y']-b['y']
            if rx*rx+ry*ry<55**2 and rx*b['vx']+ry*b['vy']>0:
                return Action(-1,1,False)
        # When the target is hidden, navigate via visible inflated-wall corners.
        if not line_clear((me['x'],me['y']),(enemy['x'],enemy['y']),obs['walls']):
            fire=False
            bank=bank_angle((me['x'],me['y']),(enemy['x'],enemy['y']),obs['walls'])
            if bank is not None:
                e=(bank-me['angle']+math.pi)%(2*math.pi)-math.pi
                turn=1 if e>0.055 else -1 if e< -0.055 else 0
                move=0
                fire=abs(e)<0.055
            else:
                target=waypoint((me['x'],me['y']),(enemy['x'],enemy['y']),obs['walls'],obs['width'],obs['height'])
                if target:
                    e=(math.atan2(target[1]-me['y'],target[0]-me['x'])-me['angle']+math.pi)%(2*math.pi)-math.pi
                    turn=1 if e>0.055 else -1 if e< -0.055 else 0
                    move=1 if abs(e)<0.6 else 0
    if name=='escape' and not fire:
        # Deterministic wall escape: reverse/turn after visible blocked movement.
        if obs['wall_blocks'][side]>0 and obs['tick']%90<20: move=-1; turn=1
    return Action(move,turn,fire)
