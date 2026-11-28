"""Portable direct18-action student. Runtime contains no search or physics."""
from pathlib import Path
import json
import os
import numpy as np
from .features import FEATURES,SCHEMA

ARCHITECTURE='96-192-192-18-joint-v1'
THREAT_ARCHITECTURE='96-plus-9-192-192-18-joint-threat-v1'
JOINT_ARCHITECTURES=(ARCHITECTURE,THREAT_ARCHITECTURE)


def make_joint(inputs=FEATURES):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(inputs,192),nn.Tanh(),nn.Linear(192,192),nn.Tanh(),nn.Linear(192,18))


def export_joint(model,path,metadata,*,threat=None):
    arrays={key:value.detach().cpu().numpy() for key,value in model.state_dict().items()}
    write_joint_arrays(path,arrays,metadata,threat=threat)


def write_joint_arrays(path,arrays,metadata,*,threat=None):
    arrays=dict(arrays)
    if any(not np.isfinite(value).all() for value in arrays.values()):raise ValueError('non-finite student weights; no checkpoint promoted')
    metadata=dict(metadata,schema=SCHEMA,features=FEATURES,architecture=THREAT_ARCHITECTURE if threat else ARCHITECTURE,
                  feature_mode='direct-opponent',action_mode='joint-greedy',outputs='move_index+9*fire')
    if threat:
        metadata['threat_schema']=threat.schema
        arrays.update({f'threat.{key}': value for key, value in threat.weights.items()})
    arrays['metadata']=np.array(json.dumps(metadata))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.part')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


class JointNetwork:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.metadata=json.loads(str(data['metadata']))
            architecture=self.metadata.get('architecture')
            if self.metadata.get('schema')!=SCHEMA or architecture not in JOINT_ARCHITECTURES or self.metadata.get('feature_mode')!='direct-opponent':raise ValueError('unsupported joint actor schema')
            self.weights=[(data[f'{i}.weight'].copy(),data[f'{i}.bias'].copy()) for i in (0,2,4)]
            self.threat=None
            if architecture==THREAT_ARCHITECTURE:
                from .threat_model import FrozenThreat
                self.threat=FrozenThreat(data,prefix='threat.',schema=self.metadata.get('threat_schema'))
        expected=((192,FEATURES+(9 if self.threat else 0)),(192,192),(18,192))
        if any(w.shape!=shape or b.shape!=(shape[0],) or not np.isfinite(w).all() or not np.isfinite(b).all() for (w,b),shape in zip(self.weights,expected)):raise ValueError('invalid joint actor weights')

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim not in (1,2) or x.shape[-1]!=FEATURES or not np.isfinite(x).all():raise ValueError('invalid joint actor observation')
        if self.threat:x=np.concatenate((x,self.threat.predict(x)),axis=-1)
        for i,(w,b) in enumerate(self.weights):
            x=x@w.T+b
            if i<2:x=np.tanh(x)
        return x
