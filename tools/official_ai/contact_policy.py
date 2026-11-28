"""Selective side-offset contact tactic; touching never bypasses the shield."""
import math
from src.arena import Action
from src.strong.model import World
from src.strong.planner import heading,error,Navigator
from src.botgeom import line_clear
from .strong_policy import StrongPolicy
from .observation import validate_snapshot
from .contact_gate import pin_pose


def contact_goal(snapshot):
    if not validate_snapshot(snapshot) or len(snapshot['tanks'])!=2:return None
    me=next(t for t in snapshot['tanks'] if t['id']==snapshot['own_id']);foe=next(t for t in snapshot['tanks'] if t['id']!=snapshot['own_id'])
    distance=math.hypot(foe['x']-me['x'],foe['y']-me['y'])
    if distance>14 or me.get('locked') or foe.get('locked'):return None
    for p in snapshot['projectiles']:
        if p['owner']==me['id'] and not p.get('deadly'):continue
        dx,dy=p['x']-me['x'],p['y']-me['y'];vx,vy=p['vx']-me.get('vx',0),p['vy']-me.get('vy',0)
        closest=max(0,min(.6,-(dx*vx+dy*vy)/max(1e-6,vx*vx+vy*vy)))
        if math.hypot(dx+vx*closest,dy+vy*closest)<3.2:return None
    c,s=math.cos(foe['angle']),math.sin(foe['angle']);side=1 if (me['x']-foe['x'])*c+(me['y']-foe['y'])*s>=0 else -1
    world=World.from_snapshot(snapshot);padded=[(a-2,b-2,c+2,d+2) for a,b,c,d in world.walls]
    for sign in (side,-side):
        target=(foe['x']+sign*c*3.8-s*.6,foe['y']+sign*s*3.8+c*.6)
        if line_clear((me['x'],me['y']),target,padded):return target
    return None


class ContactPolicy(StrongPolicy):
    def decide(self,snapshot):
        if not validate_snapshot(snapshot,allow_special=True) or len(snapshot['tanks'])!=2:
            ordinary=super().decide(snapshot);return Action(ordinary.move,ordinary.turn,False)
        world=World.from_snapshot(snapshot);side=next(i for i,t in enumerate(world.tanks) if t.id==snapshot['own_id']);me=world.tanks[side];foe=world.tanks[1-side]
        if world.round_id!=self.round_id:self.last_fire=-100;self.round_id=world.round_id
        aim=heading(foe.x-me.x,foe.y-me.y)
        if pin_pose(snapshot) is not None:
            fire=world.now-self.last_fire>.18
            if fire:self.last_fire=world.now
            self.last=dict(goal=(foe.x,foe.y),aim=aim,steering=aim,turn_seconds=0,mode='hold-side-pin',contact=dict(active=True,reason='sustain-forward-pin; owner must confirm dwell'),weights=dict(progress=4.,clearance=0.,aim=5.))
            return Action(1,0,fire)
        goal=contact_goal(snapshot);flank=goal is not None
        if goal is None:
            if self.planner.navigator is None or self.planner.map_key!=tuple(world.walls):
                self.planner.navigator=Navigator(world.walls);self.planner.map_key=tuple(world.walls)
            goal=self.planner.navigator.goal((me.x,me.y),(foe.x,foe.y))
        move=self.planner.pursue(me,goal,aim)
        steering=aim if math.dist((me.x,me.y),goal)<2 else heading(goal[0]-me.x,goal[1]-me.y)
        self.planner.steering=steering
        self.last=dict(goal=goal,aim=aim,steering=steering,turn_seconds=self.planner.turn_duration(move,me),mode='side-offset-contact' if flank else 'contact-approach',
                       contact=dict(active=flank,reason='side-offset' if flank else 'navigate-to-contact'),weights=dict(self.planner.weights,progress=4.,clearance=2.,aim=2.))
        return Action(move.move,move.turn,False)
