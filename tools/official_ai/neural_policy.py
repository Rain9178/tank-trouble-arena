"""Learned movement preferences combined with fresh same-engine forecasts."""
from pathlib import Path
import hashlib
import math
import numpy as np
from src.arena import Action
from src.neural.features import encode,MOVES
from src.neural.network import NumpyPolicy
from .observation import validate_snapshot
from .oracle import choose_reflex

DEFAULT_MODEL=Path(__file__).resolve().parents[2]/'models/neural/bc-v1.npz'


class NeuralAdvisor:
    def __init__(self,path=None,blend=.75,margin=None):
        from .variants import settings
        self.path=Path(path or settings()['model']);self.model=NumpyPolicy(self.path)
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest();self.blend=max(0,min(10,float(blend)));self.margin=margin;self.last={}

    def choose(self,intended,forecast,snapshot,meta):
        if not validate_snapshot(snapshot) or not forecast or forecast.get('test_only') or not forecast.get('live_unchanged') or forecast.get('round_id')!=snapshot['round_id']:
            self.last=dict(active=False,reason='unverified current forecast',model_sha256=self.sha256);return Action()
        baseline=choose_reflex(intended,forecast,meta.get('steering') if meta.get('goal') else None,snapshot['round_id'],meta.get('weights'))
        safe=[p for p in forecast.get('predictions',[]) if not p.get('dead',True) and 'angle' in p and 'clearance' in p]
        if not safe:
            self.last=dict(active=False,reason='all forecast actions dangerous',model_sha256=self.sha256);return baseline
        features=encode(snapshot) if self.model.metadata.get('feature_mode')=='direct-opponent' else encode(snapshot,meta.get('goal'),meta.get('steering'))
        output=self.model.predict(features);logits=output[:9]
        own=next(t for t in snapshot['tanks'] if t['id']==snapshot['own_id']);weights=dict(progress=2.,clearance=2.2,aim=1.8);weights.update(meta.get('weights') or {})
        steering=meta.get('steering',own['angle'])
        def rule_score(p):
            gap=abs((steering-p['angle']+math.pi)%(2*math.pi)-math.pi) if meta.get('goal') else 0
            prior=.05 if (p['move'],p['turn'])==(intended.move,intended.turn) else 0
            return p.get('progress',0)*weights['progress']+min(8,p['clearance'])*weights['clearance']-gap*weights['aim']-.05*abs(p['turn'])+prior
        if self.margin is not None:
            best_rule=max(safe,key=rule_score);best_score=rule_score(best_rule)
            safe=[p for p in safe if rule_score(p)>=best_score-max(0,self.margin)-1e-6 and p['clearance']>=best_rule['clearance']-.35]
        def score(p):
            rule=rule_score(p)
            learned=float(np.clip(logits[MOVES.index((p['move'],p['turn']))]-logits.max(),-5,0))
            return rule+self.blend*learned
        best=max(safe,key=score) if self.blend else next(p for p in safe if (p['move'],p['turn'])==(baseline.move,baseline.turn))
        chosen=Action(best['move'],best['turn'],intended.fire)
        self.last=dict(active=True,model_sha256=self.sha256,blend=self.blend,margin=self.margin,eligible_actions=len(safe),changed_rule_action=(chosen.move,chosen.turn)!=(baseline.move,baseline.turn),
                       rule_action=dict(move=baseline.move,turn=baseline.turn),network_preference=dict(move=MOVES[int(logits.argmax())][0],turn=MOVES[int(logits.argmax())][1]),
                       fire_probability=float(1/(1+np.exp(-np.clip(output[9],-30,30)))),fire_head_used=False)
        return chosen
