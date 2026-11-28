"""Select the declared portable actor architecture without importing Torch."""
import json
import numpy as np
from .network import NumpyPolicy
from .joint import ARCHITECTURE,JointNetwork


def load_actor(path):
    with np.load(path,allow_pickle=False) as archive:metadata=json.loads(str(archive['metadata']))
    return JointNetwork(path) if metadata.get('architecture')==ARCHITECTURE else NumpyPolicy(path)
