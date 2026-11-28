"""Direct actor: no tactical goals, search worker or physical action filter."""
from pathlib import Path
import hashlib
import numpy as np
from src.arena import Action
from src.neural.features import encode,MOVES
from src.neural.loading import load_actor
from src.neural.joint import ARCHITECTURE as JOINT_ARCHITECTURE
from .observation import validate_snapshot


class PurePolicy:
    def __init__(self,path):
        self.path=Path(path);self.model=load_actor(self.path)
        if self.model.metadata.get('feature_mode','navigation')!='direct-opponent':raise ValueError('pure checkpoint feature mode must be direct-opponent')
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest();self.last={};self.rng=np.random.default_rng(71)

    def step(self,reader,snapshot,held=()):
        action_mode=self.model.metadata.get('action_mode','greedy')
        joint=self.model.metadata.get('architecture')==JOINT_ARCHITECTURE
        self.last=dict(variant='pure',pipeline='direct-network',controller_version='pure-joint-v1' if joint else 'pure-v1',physics_shield=False,model_sha256=self.sha256,feature_mode='direct-opponent',action_mode=action_mode,architecture=self.model.metadata.get('architecture'),turn_seconds=.03)
        if not validate_snapshot(snapshot,allow_special=True):
            self.last.update(suspended=True,reason='unverified current state');return Action()
        output=self.model.predict(encode(snapshot))
        if joint:
            p=np.exp(output-output.max());p/=p.sum();index=int(np.argmax(output));move,turn=MOVES[index%9]
            self.last.update(suspended=False,fire_probability=float(p[9:].sum()))
            return Action(move,turn,index>=9)
        probability=float(1/(1+np.exp(-np.clip(output[9],-30,30))))
        if action_mode=='sampled':
            p=np.exp(output[:9]-output[:9].max());p/=p.sum();index=int(self.rng.choice(9,p=p));fire=self.rng.random()<probability
        else:index=int(np.argmax(output[:9]));fire=bool(output[9]>=0)
        move,turn=MOVES[index]
        self.last.update(suspended=False,fire_probability=float(1/(1+np.exp(-np.clip(output[9],-30,30)))))
        return Action(move,turn,fire)

    def close(self):pass
