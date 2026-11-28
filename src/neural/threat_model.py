"""Portable prediction of which tank movements encounter an incoming shell."""
from pathlib import Path

import numpy as np

from .features import FEATURES, MOVES

THREAT_SCHEMA = 'tank-ego-96-to-nine-shell-threat-v1'
BALLISTIC_SCHEMA = 'tank-ego-96-ballistic-hints-to-nine-shell-threat-v2'
THREAT_LAYERS = ((0, 96, FEATURES), (2, 48, 96), (4, len(MOVES), 48))
THREAT_HORIZON = .55


def make_threat(schema=THREAT_SCHEMA):
    from torch import nn

    layers = []
    for index, outputs, inputs in THREAT_LAYERS:
        if index:
            layers.append(nn.Tanh())
        layers.append(nn.Linear(inputs+(18 if index==0 and schema==BALLISTIC_SCHEMA else 0), outputs))
    return nn.Sequential(*layers)


def ballistic_hints(observations):
    """Closest line-of-flight separation and arrival time for each movement."""
    x = np.asarray(observations,dtype=np.float32)
    bullets=x[...,34:76].reshape((*x.shape[:-1],6,7))
    points=bullets[...,:2]*25.
    velocities=bullets[...,2:4]*18.
    hazardous=(np.abs(velocities).sum(axis=-1)>.01) & ((bullets[...,5]<.5)|(bullets[...,4]>.5))
    controls=np.asarray(MOVES,dtype=np.float32)
    speed=np.where(controls[:,0]>0,15.95,np.where(controls[:,0]<0,-12.8,0.)).astype(np.float32)
    yaw=controls[:,1]*.15
    motion=speed[:,None]*np.stack((np.sin(yaw),np.cos(yaw)),axis=-1)
    relative=velocities[...,None,:,:]-motion[:,None,:]
    initial=points[...,None,:,:]
    closest=np.clip(-(initial*relative).sum(-1)/np.maximum((relative*relative).sum(-1),1e-4),0,THREAT_HORIZON)
    separation=np.linalg.norm(initial+closest[...,None]*relative,axis=-1)
    separation=np.where(hazardous[...,None,:],separation,26.)
    nearest=separation.argmin(-1)[...,None]
    distance=np.take_along_axis(separation,nearest,axis=-1)[...,0]
    time_to=np.take_along_axis(closest,nearest,axis=-1)[...,0]
    time_to=np.where(distance<26.,time_to,THREAT_HORIZON)
    return np.concatenate((np.clip(distance/10.,0,2.6),time_to/THREAT_HORIZON),axis=-1).astype(np.float32)


def threat_inputs(observations, schema):
    result=np.array(observations,dtype=np.float32,copy=True)
    result[..., -4:]=0
    return np.concatenate((result,ballistic_hints(result)),axis=-1) if schema==BALLISTIC_SCHEMA else result


def dodge_cost(risk):
    """Penalize confident collisions only if the movement set offers an escape."""
    risk=np.asarray(risk)
    escape=np.any(risk<=.18,axis=-1,keepdims=True)
    return ((risk>=.8)&escape).astype(np.float32)


class FrozenThreat:
    def __init__(self, arrays, prefix='', *, schema=THREAT_SCHEMA):
        if schema not in (THREAT_SCHEMA,BALLISTIC_SCHEMA):
            raise ValueError('Unknown threat predictor schema.')
        self.schema=schema
        self.weights = {}
        for index, output, inputs in THREAT_LAYERS:
            if index==0 and schema==BALLISTIC_SCHEMA:inputs+=18
            for kind, shape in (('weight', (output, inputs)), ('bias', (output,))):
                key = f'{index}.{kind}'
                value = arrays[prefix + key]
                if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                    raise ValueError('Invalid threat predictor weights.')
                self.weights[key] = value.copy()

    @classmethod
    def from_torch(cls, model, schema=THREAT_SCHEMA):
        return cls({key: tensor.detach().cpu().numpy() for key, tensor in model.state_dict().items()},schema=schema)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as arrays:
            return cls(arrays,schema=str(arrays['schema']))

    def predict(self, observations):
        result = np.asarray(observations, dtype=np.float32)
        if result.ndim not in (1, 2) or result.shape[-1] != FEATURES or not np.isfinite(result).all():
            raise ValueError('Invalid threat observation.')
        result = threat_inputs(result,self.schema)
        for index, _, _ in THREAT_LAYERS:
            result = result @ self.weights[f'{index}.weight'].T + self.weights[f'{index}.bias']
            if index != THREAT_LAYERS[-1][0]:
                result = np.tanh(result)
        return 1 / (1 + np.exp(-np.clip(result, -30, 30)))


def threat_labels(world, side):
    from src.arena import Action
    from src.neural.hybrid_lane import forecast_action

    choices = [Action(*move) for move in MOVES]
    forecast = forecast_action(world, side, choices, None, horizon=THREAT_HORIZON)
    return np.asarray([row['dead'] for row in forecast['predictions']], dtype=np.float32)
