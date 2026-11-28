"""NumPy inference for the pinned Killfield Hybrid browser export."""
import json

import numpy as np


OBS_DIM = 1028
BULLET_SLOTS = 10
DODGE = slice(1018, 1027)


class HybridExport:
    def __init__(self, manifest, weights):
        self.manifest = json.loads(manifest)
        self.weights = np.frombuffer(weights, dtype='<f4')
        schema = tuple(self.manifest[key] for key in ('schema', 'observation', 'actions', 'floats'))
        if schema != (24, OBS_DIM, 18, self.weights.size):
            raise ValueError('Killfield Hybrid export has an incompatible schema')
        self.tensors = {}
        for name, entry in self.manifest['tensors'].items():
            start, length, shape = entry['offset'], entry['length'], entry['shape']
            self.tensors[name] = self.weights[start:start + length].reshape(shape)

    def dense(self, inputs, name, activation=None):
        outputs = inputs @ self.tensors[name + '.weight'].T + self.tensors[name + '.bias']
        return activation(outputs) if activation is not None else outputs

    def conv(self, inputs, name, stride):
        padded = np.pad(inputs, ((0, 0), (0, 0), (1, 1), (1, 1)))
        window = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
        window = window[:, :, ::stride, ::stride].transpose(0, 2, 3, 1, 4, 5)
        batch, height, width, channels, _, _ = window.shape
        weights = self.tensors[name + '.weight'].reshape(-1, channels * 9)
        outputs = window.reshape(batch, height, width, channels * 9) @ weights.T
        return relu(outputs + self.tensors[name + '.bias']).transpose(0, 3, 1, 2)

    def logits(self, observations, bullet_masks, dodge=None):
        obs = np.asarray(observations, dtype=np.float32).reshape(-1, OBS_DIM)
        mask = np.asarray(bullet_masks, dtype=bool).reshape(len(obs), BULLET_SLOTS)
        safety = obs[:, DODGE] if dodge is None else np.asarray(dodge, dtype=np.float32).reshape(len(obs), 9)
        grid = obs[:, :840].reshape(-1, 12, 10, 7).transpose(0, 3, 1, 2)
        grid = self.conv(self.conv(grid, 'map.0', 1), 'map.2', 2)
        map_features = self.dense(grid.reshape(len(obs), -1), 'map.5', np.tanh)

        bullets = obs[:, 900:1000].reshape(-1, BULLET_SLOTS, 10)
        encoded = self.dense(self.dense(bullets, 'bullets.0', relu), 'bullets.2', relu)
        encoded *= mask[:, :, None]
        count = np.maximum(1, mask.sum(axis=1, keepdims=True)).astype(np.float32)
        bullet_mean = encoded.sum(axis=1) / count
        bullet_peak = encoded.max(axis=1)

        scalars = np.concatenate((obs[:, 840:900], obs[:, 1000:]), axis=1)
        scalar_features = self.dense(scalars, 'scalars.0', np.tanh)
        joined = np.concatenate((map_features, scalar_features, bullet_mean, bullet_peak), axis=1)
        features = self.dense(joined, 'trunk.0', np.tanh)
        logits = self.dense(features, 'actor')
        dodge_scale = (self.tensors['dodge_alpha_old'] +
                       self.dense(self.dense(features, 'dodge_delta.0', np.tanh), 'dodge_delta.2'))
        ammo_scale, quality_scale, lock_scale, suicide_scale = (
            self.dense(self.dense(features, 'ammo_delta.0', np.tanh), 'ammo_delta.2') +
            self.tensors['ammo_alpha_old']).T
        ammo, hit, suicide, eta = obs[:, [863, 890, 891, 893]].T
        hit_soon = hit * (1 - np.clip(eta * 3, 0, 1))
        fire_bias = (ammo_scale * ammo + quality_scale * hit_soon -
                     lock_scale * ((1 - ammo) ** 2) * (1 - hit_soon) - suicide_scale * suicide)
        logits += np.repeat(dodge_scale * safety, 2, axis=1)
        logits[:, 1::2] += fire_bias[:, None]
        idle_pressure = np.clip((obs[:, 1027] * 25 - 8) / 17, 0, 1)
        logits[:, 8:10] -= (idle_pressure * self.tensors['idle_logit_penalty'])[:, None]
        return logits


def relu(inputs):
    return np.maximum(inputs, 0)
