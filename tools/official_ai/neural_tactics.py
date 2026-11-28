"""A learned pressure-fire proposal, evaluated away from the input owner."""
from pathlib import Path
import hashlib
import math
import time
import numpy as np
from src.arena import Action
from src.neural.features import encode
from src.neural.network import NumpyPolicy
from src.strong.model import World
from src.strong.planner import heading,error
from src.botgeom import line_clear
from .strong_policy import StrongPolicy
from .observation import validate_snapshot


class NeuralTactics(StrongPolicy):
    def __init__(self,fire_model,threshold=.65,max_distance=18,pressure_progress=None):
        super().__init__();self.fire_model=NumpyPolicy(fire_model);self.fire_hash=hashlib.sha256(Path(fire_model).read_bytes()).hexdigest()
        if not math.isfinite(threshold) or not 0<threshold<1:raise ValueError('invalid fire threshold')
        if not math.isfinite(max_distance) or not 0<max_distance<=40:raise ValueError('invalid pressure distance')
        if pressure_progress is not None and (not math.isfinite(pressure_progress) or not 0<=pressure_progress<=10):raise ValueError('invalid progress weight')
        self.threshold=threshold;self.max_distance=max_distance;self.pressure_progress=pressure_progress

    def decide(self,snapshot):
        base=super().decide(snapshot);info=dict(approved=False,considered=False,model_sha256=self.fire_hash,threshold=self.threshold)
        self.last['network_fire']=info
        if self.pressure_progress is not None and validate_snapshot(snapshot) and len(snapshot['tanks'])==2:
            self.last['weights']=dict(self.last.get('weights',{}),progress=self.pressure_progress)
        if not validate_snapshot(snapshot) or len(snapshot['tanks'])!=2 or snapshot.get('upgrades') or base.fire:return base
        world=World.from_snapshot(snapshot);side=next(i for i,t in enumerate(world.tanks) if t.id==snapshot['own_id']);me=world.tanks[side];foe=world.tanks[1-side]
        if me.locked or world.now-self.last_fire<.35 or sum(p.owner==me.id for p in world.projectiles)>=4:return base
        features=encode(snapshot) if self.fire_model.metadata.get('feature_mode')=='direct-opponent' else encode(snapshot,self.last.get('goal'),self.last.get('steering'))
        output=self.fire_model.predict(features)
        probability=float(1/(1+np.exp(-np.clip(output[9],-30,30))));info['probability']=probability
        if probability<self.threshold:return base
        distance=math.dist((me.x,me.y),(foe.x,foe.y));lead=min(.25,distance/18)*.6
        target=(foe.x+foe.vx*lead,foe.y+foe.vy*lead);aim=heading(target[0]-me.x,target[1]-me.y)
        padded=[(a-.3,b-.3,c+.3,d+.3) for a,b,c,d in world.walls]
        if abs(error(aim,me.angle))>.16 or not line_clear((me.x,me.y),target,padded):return base
        info['considered']=True;started=time.perf_counter();goal=self.last.get('goal',target)
        futures=[self.planner.shot_trial(world,side,base,goal,aim,k) for k in range(3)]
        info.update(losses=sum(x['loss'] for x in futures),wins=sum(x['win'] for x in futures),decision_ms=(time.perf_counter()-started)*1000)
        self.last['decision_ms']=self.last.get('decision_ms',0)+info['decision_ms']
        if info['losses'] or (not info['wins'] and distance>self.max_distance):return base
        info['approved']=True;self.last_fire=world.now
        return Action(base.move,base.turn,True)
