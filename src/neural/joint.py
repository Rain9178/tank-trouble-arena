"""Portable direct18-action student. Runtime contains no search or physics."""
from pathlib import Path
import json
import os
import numpy as np
from .features import FEATURES,SCHEMA

ARCHITECTURE='96-192-192-18-joint-v1'


def make_joint():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(FEATURES,192),nn.Tanh(),nn.Linear(192,192),nn.Tanh(),nn.Linear(192,18))


def export_joint(model,path,metadata):
    arrays={key:value.detach().cpu().numpy() for key,value in model.state_dict().items()}
    if any(not np.isfinite(value).all() for value in arrays.values()):raise ValueError('non-finite student weights; no checkpoint promoted')
    arrays['metadata']=np.array(json.dumps(dict(metadata,schema=SCHEMA,features=FEATURES,architecture=ARCHITECTURE,feature_mode='direct-opponent',action_mode='joint-greedy',outputs='move_index+9*fire')))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.part')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


class JointNetwork:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.metadata=json.loads(str(data['metadata']))
            if self.metadata.get('schema')!=SCHEMA or self.metadata.get('architecture')!=ARCHITECTURE or self.metadata.get('feature_mode')!='direct-opponent':raise ValueError('unsupported joint actor schema')
            self.weights=[(data[f'{i}.weight'].copy(),data[f'{i}.bias'].copy()) for i in (0,2,4)]
        expected=((192,FEATURES),(192,192),(18,192))
        if any(w.shape!=shape or b.shape!=(shape[0],) or not np.isfinite(w).all() or not np.isfinite(b).all() for (w,b),shape in zip(self.weights,expected)):raise ValueError('invalid joint actor weights')

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim not in (1,2) or x.shape[-1]!=FEATURES or not np.isfinite(x).all():raise ValueError('invalid joint actor observation')
        for i,(w,b) in enumerate(self.weights):
            x=x@w.T+b
            if i<2:x=np.tanh(x)
        return x
