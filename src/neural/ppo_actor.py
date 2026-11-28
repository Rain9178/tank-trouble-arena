"""Train either portable actor schema with a common PPO action distribution."""
import torch
from torch import nn

from .joint import JointNetwork, export_joint, make_joint
from .loading import load_actor
from .network import export_numpy, make_network


def split_action_logits(output):
    movement = output[:, :9]
    return torch.cat((movement, movement + output[:, 9:10]), dim=-1)


class LeagueActor(nn.Module):
    def __init__(self, initial):
        super().__init__()
        actor = load_actor(initial)
        self.metadata = actor.metadata
        self.joint = isinstance(actor, JointNetwork)
        self.actor = make_joint() if self.joint else make_network()
        weights = {}
        for index, (weight, bias) in zip((0, 2, 4), actor.weights):
            weights[f'{index}.weight'] = torch.from_numpy(weight)
            weights[f'{index}.bias'] = torch.from_numpy(bias)
        self.actor.load_state_dict(weights)
        if self.joint:
            self.value = nn.Linear(self.actor[4].in_features, 1)
            nn.init.zeros_(self.value.weight)
            nn.init.zeros_(self.value.bias)

    def forward(self, observations):
        if self.joint:
            hidden = observations
            for index in range(4):
                hidden = self.actor[index](hidden)
            return self.actor[4](hidden), self.value(hidden).squeeze(-1)
        output = self.actor(observations)
        return split_action_logits(output), output[:, 10]

    def export(self, path, metadata):
        write = export_joint if self.joint else export_numpy
        write(self.actor, path, metadata)
