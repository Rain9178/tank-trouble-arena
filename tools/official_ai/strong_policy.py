"""Official-local adapter for the versioned tactical search."""
import json
import math
from pathlib import Path
from src.arena import Action
from src.strong.model import World
from src.strong.planner import Planner
from src.strong.planner import error,heading
from src.botgeom import line_clear
from .observation import validate_snapshot


class StrongPolicy:
    def __init__(self):
        config=Path(__file__).resolve().parents[2]/'configs'/'strong-ai.json'
        weights=json.loads(config.read_text(encoding='utf8')).get('weights') if config.exists() else None
        self.planner=Planner(weights);self.special=Planner(weights,horizon=.45)
        self.last={};self.last_fire=-100;self.round_id=None

    def decide(self,snapshot):
        if not validate_snapshot(snapshot,allow_special=True):
            self.last={'suspended':True,'reason':'unsupported or unverified current local state'}
            return Action()
        w=World.from_snapshot(snapshot)
        side=next(i for i,t in enumerate(w.tanks) if t.id==snapshot['own_id'])
        if w.round_id!=self.round_id:self.last_fire=-100;self.round_id=w.round_id
        if len(w.tanks)==1:
            action=self.planner.survive(w,side)
            self.last=dict(self.planner.last,suspended=False)
            return action
        normal=validate_snapshot(snapshot)
        controller=self.planner if normal else self.special
        # Unmodelled explosives/curving projectiles get a larger local avoidance
        # envelope. This is a conservative fallback, not accurate weapon physics.
        if not normal:
            for p,source in zip(w.projectiles,snapshot['projectiles']):
                if source.get('type') in (3,6):p.radius=max(p.radius,2.5)
        own=w.tanks[side];enemy=w.tanks[1-side]
        action=controller.decide(w,side,allow_fire=own.weapon==-1 and not snapshot.get('unsupported'))
        fire=action.fire
        if own.weapon in (0,1,2,3,4,5,6) and not own.locked and not snapshot.get('upgrades'):
            aim=heading(enemy.x-own.x,enemy.y-own.y)
            aligned=abs(error(aim,own.angle))<(.14 if own.weapon in (0,3) else .22)
            fire=aligned and line_clear((own.x,own.y),(enemy.x,enemy.y),w.walls)
            if own.weapon==4: # mine launches backward: only place while retreating.
                fire=action.move<0 and math.dist((own.x,own.y),(enemy.x,enemy.y))<12
        fire=fire and (own.weapon==5 or w.now-self.last_fire>.18)
        if fire:self.last_fire=w.now
        self.last=dict(controller.last,suspended=False,mode='normal' if normal else 'special-conservative')
        return Action(action.move,action.turn,fire)
