"""Conservative current-pose contact permission, not an invulnerability claim."""
import math
import time
from src.strong.model import World,tank_shapes,hit_tank
from .observation import validate_snapshot


def _separation(a,b):
    gaps=[]
    for polygon in (a,b):
        for p,q in zip(polygon,polygon[1:]+polygon[:1]):
            nx,ny=q[1]-p[1],p[0]-q[0];scale=math.hypot(nx,ny)
            if not scale:continue
            aa=[(x*nx+y*ny)/scale for x,y in a];bb=[(x*nx+y*ny)/scale for x,y in b]
            gaps.append(max(min(bb)-max(aa),min(aa)-max(bb)))
    return max(gaps,default=float('inf'))


def pin_pose(snapshot):
    if not validate_snapshot(snapshot,allow_special=True) or len(snapshot['tanks'])!=2:return None
    world=World.from_snapshot(snapshot);me=next(t for t in world.tanks if t.id==snapshot['own_id']);foe=next(t for t in world.tanks if t.id!=me.id)
    if me.locked or foe.locked or math.dist((me.x,me.y),(foe.x,foe.y))>6:return None
    lateral=(me.x-foe.x)*math.cos(foe.angle)+(me.y-foe.y)*math.sin(foe.angle)
    if abs(lateral)<2:return None
    aim=math.atan2(foe.x-me.x,-(foe.y-me.y))
    if abs((aim-me.angle+math.pi)%(2*math.pi)-math.pi)>.16:return None
    gap=min(_separation(a,b) for a in tank_shapes(me) for b in tank_shapes(foe))
    if gap>.25:return None
    muzzle=lambda t:(t.x+math.sin(t.angle)*2.5,t.y-math.cos(t.angle)*2.5)
    fx,fy=muzzle(foe)
    # Reject a pose exposed to the opponent's present straight barrel ray.
    if hit_tank(fx,fy,math.sin(foe.angle)*8,-math.cos(foe.angle)*8,me) is not None:return None
    mx,my=muzzle(me)
    if hit_tank(mx,my,math.sin(me.angle)*6,-math.cos(me.angle)*6,foe) is None:return None
    return dict(key=(snapshot['round_id'],me.id,foe.id),relative=(me.x-foe.x,me.y-foe.y),angle=foe.angle,gap=gap)


class ContactFireGate:
    def __init__(self,clock=time.monotonic,dwell=.15):
        self.clock=clock;self.dwell=dwell;self.anchor=None;self.since=None;self.last_seen=None;self.last={}

    def check(self,snapshot):
        now=self.clock();pose=pin_pose(snapshot)
        changed=pose is None or self.anchor is None or pose['key']!=self.anchor['key']
        if not changed:
            changed=(math.dist(pose['relative'],self.anchor['relative'])>.45 or
                     abs((pose['angle']-self.anchor['angle']+math.pi)%(2*math.pi)-math.pi)>.12 or
                     self.last_seen is None or now-self.last_seen>.5)
        if changed:self.anchor=pose;self.since=now if pose else None
        self.last_seen=now
        duration=now-self.since if pose and self.since is not None else 0
        approved=pose is not None and duration>=self.dwell
        self.last=dict(approved=approved,stable_seconds=duration,reason='stable-side-pin' if approved else 'settling-contact' if pose else 'not-pinned',gap=pose['gap'] if pose else None)
        return approved
