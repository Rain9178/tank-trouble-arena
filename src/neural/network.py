"""Torch training, portable NumPy inference; no pickle in deployed checkpoints."""
from pathlib import Path
import json
import os
import numpy as np
from .features import FEATURES,SCHEMA


def make_network(hidden=128):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(FEATURES,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,11))


def export_numpy(model,path,metadata=None):
    arrays={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
    arrays['metadata']=np.array(json.dumps(dict(metadata or {},schema=SCHEMA,features=FEATURES,architecture='96-128-128-11-tanh')))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.part')
    with temporary.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


class NumpyPolicy:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.metadata=json.loads(str(data['metadata']))
            if self.metadata.get('schema')!=SCHEMA:raise ValueError('network feature schema mismatch')
            self.weights=[(data[f'{i}.weight'].copy(),data[f'{i}.bias'].copy()) for i in (0,2,4)]
        if any(not np.isfinite(v).all() for pair in self.weights for v in pair):raise ValueError('non-finite network weights')
        if self.weights[0][0].shape[1]!=FEATURES or self.weights[-1][0].shape[0]!=11:raise ValueError('network dimensions mismatch')

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.shape[-1]!=FEATURES or not np.isfinite(x).all():raise ValueError('invalid network input')
        for i,(w,b) in enumerate(self.weights):
            x=x@w.T+b
            if i<2:x=np.tanh(x)
        return x
