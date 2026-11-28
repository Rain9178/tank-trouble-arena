"""Close learned shot proposals; only the input owner's native gate may fire."""
import math
import numpy as np
from src.arena import Action
from src.strong.model import World
from src.strong.planner import heading,error
from src.botgeom import line_clear
from src.neural.features import encode
from .strong_policy import StrongPolicy
from .neural_tactics import NeuralTactics
from .observation import validate_snapshot


class NativePressureTactics(NeuralTactics):
    def __init__(self,fire_model,threshold=.2,max_distance=12,pressure_progress=3.5):
        if not 0<max_distance<=12:raise ValueError('native pressure proposal distance must be within12')
        super().__init__(fire_model,threshold,max_distance,pressure_progress)

    def decide(self,snapshot):
        base=StrongPolicy.decide(self,snapshot)
        info=dict(approved=False,considered=False,model_sha256=self.fire_hash,threshold=self.threshold,native_shield_required=True,approval_scope='proposal only')
        self.last['network_fire']=info
        normal=validate_snapshot(snapshot) and len(snapshot['tanks'])==2 and not snapshot.get('upgrades')
        if normal and self.pressure_progress is not None:self.last['weights']=dict(self.last.get('weights',{}),progress=self.pressure_progress)
        if not normal or base.fire:return base
        world=World.from_snapshot(snapshot);me=next(t for t in world.tanks if t.id==snapshot['own_id']);foe=next(t for t in world.tanks if t.id!=me.id)
        if me.locked or world.now-self.last_fire<.35 or sum(p.owner==me.id for p in world.projectiles)>=4:
            info['reason']='cooldown-ammo-or-lock';return base
        distance=math.dist((me.x,me.y),(foe.x,foe.y))
        if distance>self.max_distance:info['reason']='outside-close-proposal-range';return base
        target=(foe.x+foe.vx*min(.15,distance/18)*.6,foe.y+foe.vy*min(.15,distance/18)*.6)
        aim=heading(target[0]-me.x,target[1]-me.y);padded=[(a-.3,b-.3,c+.3,d+.3) for a,b,c,d in world.walls]
        if abs(error(aim,me.angle))>.16 or not line_clear((me.x,me.y),target,padded):
            info['reason']='alignment-or-wall';return base
        x=encode(snapshot) if self.fire_model.metadata.get('feature_mode')=='direct-opponent' else encode(snapshot,self.last.get('goal'),self.last.get('steering'))
        output=self.fire_model.predict(x);probability=float(1/(1+np.exp(-np.clip(output[9],-30,30))))
        info.update(probability=probability,considered=True)
        if probability<self.threshold:info['reason']='below-network-threshold';return base
        info.update(approved=True,reason='await-native-shot-forecast');self.last_fire=world.now
        return Action(base.move,base.turn,True)
