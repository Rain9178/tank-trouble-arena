"""NumPy PPO for portable direct-18 actors and an in-memory shared critic."""

import math

import numpy as np

from .features import FEATURES
from .joint import JointNetwork, write_joint_arrays
from .threat_model import FrozenThreat


ACTOR_LAYERS = (0, 2, 4)


def generalized_advantage(rewards, values, terminals, last_value, gamma=.995, lam=.95):
    """Compute lane-wise GAE over matching time-by-lane arrays."""
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError('gamma and lambda must lie in [0, 1]')
    rewards, values, last_value = map(np.asarray, (rewards, values, last_value))
    dtype = np.result_type(rewards, values, last_value, np.float32)
    if dtype.kind != 'f':
        raise ValueError('GAE requires real numeric rewards, values and bootstrap estimates')
    rewards = rewards.astype(dtype, copy=False)
    values = values.astype(dtype, copy=False)
    last_value = last_value.astype(dtype, copy=False)
    terminals = np.asarray(terminals)
    if (rewards.ndim != 2 or not rewards.size or values.shape != rewards.shape or terminals.shape != rewards.shape
            or last_value.shape != (rewards.shape[1],)):
        raise ValueError('GAE needs time-by-lane arrays and a bootstrap value per lane')
    if any(not np.isfinite(array).all() for array in (rewards, values, last_value)):
        raise ValueError('non-finite GAE input')
    if terminals.dtype != np.bool_:
        if not np.all((terminals == 0) | (terminals == 1)):
            raise ValueError('terminal flags must be boolean or 0/1')
        terminals = terminals.astype(bool)
    advantage = np.empty_like(rewards)
    running = np.zeros_like(last_value)
    following = last_value
    with np.errstate(over='ignore', invalid='ignore'):
        for tick in range(len(rewards) - 1, -1, -1):
            active = ~terminals[tick]
            delta = rewards[tick] + gamma * following * active - values[tick]
            running = delta + gamma * lam * active * running
            advantage[tick] = running
            following = values[tick]
        returns = advantage + values
    if not np.isfinite(advantage).all() or not np.isfinite(returns).all():
        raise ValueError('non-finite GAE result')
    return advantage, returns


def _log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _ppo_derivatives(logits, values, actions, old_log_probs, advantages, returns, *,
                     clip_ratio, value_weight, entropy_weight, anchor_weight, anchor_log_probs):
    """Return PPO metrics and analytical derivatives for logits and values."""
    logits = np.asarray(logits)
    if logits.ndim != 2 or not logits.size:
        raise ValueError('PPO logits must be a nonempty batch of action scores')
    count, choices = logits.shape
    dtype = np.result_type(logits.dtype, np.float32)
    if dtype.kind != 'f':
        raise ValueError('PPO requires real floating-point action scores')
    logits = logits.astype(dtype, copy=False)
    actions = np.asarray(actions)
    if actions.shape != (count,) or actions.dtype.kind not in 'iu' or np.any((actions < 0) | (actions >= choices)):
        raise ValueError('invalid PPO action indices')
    values, old_log_probs, advantages, returns = (np.asarray(array, dtype=dtype)
                                                   for array in (values, old_log_probs, advantages, returns))
    if any(array.shape != (count,) or not np.isfinite(array).all()
           for array in (values, old_log_probs, advantages, returns)) or not np.isfinite(logits).all():
        raise ValueError('PPO inputs must be finite and have one row per action')

    if anchor_weight:
        anchor_log_probs = np.asarray(anchor_log_probs, dtype=dtype)
        if anchor_log_probs.shape != logits.shape or not np.isfinite(anchor_log_probs).all():
            raise ValueError('anchor log probabilities must be finite and match the action scores')

    rows = np.arange(count)
    lower, upper = math.log1p(-clip_ratio), math.log1p(clip_ratio)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        log_probs = _log_softmax(logits)
        probabilities = np.exp(log_probs)
        log_ratio = log_probs[rows, actions] - old_log_probs
        # The minimum clips the upper tail for gains and the lower tail for losses.
        high = (advantages > 0) & (log_ratio > upper)
        low = (advantages < 0) & (log_ratio < lower)
        frozen = high | low
        effective_log_ratio = np.where(high, upper, np.where(low, lower, log_ratio))
        effective_log_ratio = np.where(advantages == 0, 0., effective_log_ratio)
        objective = advantages * np.exp(effective_log_ratio)
        policy_loss = -objective.mean()
        policy_slope = np.where(frozen, 0., -objective / count)
        d_logits = -policy_slope[:, None] * probabilities
        d_logits[rows, actions] += policy_slope

        residual = values - returns
        value_loss = np.mean(residual * residual)
        d_values = (2 * value_weight / count) * residual
        row_entropy = -(probabilities * log_probs).sum(axis=-1)
        entropy = row_entropy.mean()
        d_logits += (entropy_weight / count) * probabilities * (log_probs + row_entropy[:, None])

        anchor_kl = 0.
        if anchor_weight:
            target = np.exp(anchor_log_probs)
            if not np.allclose(target.sum(axis=-1), 1., rtol=1e-5, atol=1e-6):
                raise ValueError('anchor log probabilities must encode a normalized categorical distribution')
            anchor_kl = (target * (anchor_log_probs - log_probs)).sum(axis=-1).mean()
            d_logits += (anchor_weight / count) * (probabilities - target)
        loss = policy_loss + value_weight * value_loss - entropy_weight * entropy + anchor_weight * anchor_kl
        metrics = dict(loss=float(loss), policy_loss=float(policy_loss), value_loss=float(value_loss),
                       entropy=float(entropy), anchor_kl=float(anchor_kl), approx_kl=float(-log_ratio.mean()),
                       clip_fraction=float(np.mean((log_ratio < lower) | (log_ratio > upper))),
                       policy_clip_fraction=float(np.mean(frozen)))
    if (not all(map(math.isfinite, metrics.values())) or not np.isfinite(d_logits).all()
            or not np.isfinite(d_values).all()):
        raise ValueError('non-finite PPO loss or derivatives')
    return metrics, d_logits, d_values


def _actor_layers(inputs, parameters):
    first = np.tanh(inputs @ parameters['0.weight'].T + parameters['0.bias'])
    second = np.tanh(first @ parameters['2.weight'].T + parameters['2.bias'])
    logits = second @ parameters['4.weight'].T + parameters['4.bias']
    return logits, first, second


class NumpyPPO:
    """Warm-start a direct-18 joint actor and train one supplied minibatch at a time."""

    def __init__(self, initial, *, threat=None, learning_rate=1.5e-4, anchor_weight=.08, value_weight=.3,
                 entropy_weight=.008, clip_ratio=.2, max_grad_norm=.5):
        if (not 0 < clip_ratio < 1 or not all(math.isfinite(x) and x > 0 for x in (learning_rate, max_grad_norm))
                or not all(math.isfinite(x) and x >= 0 for x in (anchor_weight, value_weight, entropy_weight))):
            raise ValueError('invalid PPO hyperparameters')
        actor = JointNetwork(initial)
        self.metadata = actor.metadata.copy()
        self.threat = actor.threat
        if threat is not None:
            if not isinstance(threat, FrozenThreat) or actor.threat is not None:
                raise ValueError('a frozen predictor can extend a plain joint actor once')
            self.threat = FrozenThreat(threat.weights, schema=threat.schema)
        parameters = {}
        for index, (weight, bias) in zip(ACTOR_LAYERS, actor.weights):
            if index == 0 and threat is not None:
                weight = np.pad(weight, ((0, 0), (0, 9)))
            for suffix, array in (('weight', weight), ('bias', bias)):
                if array.dtype.kind != 'f' or array.dtype.itemsize > 8:
                    raise ValueError('PPO requires real floating-point actor parameters')
                parameters[f'{index}.{suffix}'] = array.astype(np.result_type(array.dtype, np.float32), copy=False)
        self.inputs = parameters['0.weight'].shape[1]
        self._anchor = {key: array.copy() for key, array in parameters.items()} if anchor_weight else None
        critic_dtype = parameters['4.weight'].dtype
        parameters['value.weight'] = np.zeros(parameters['4.weight'].shape[1], dtype=critic_dtype)
        parameters['value.bias'] = np.zeros(1, dtype=critic_dtype)
        self._parameters = parameters
        self._moment = {key: np.zeros_like(array) for key, array in parameters.items()}
        self._variance = {key: np.zeros_like(array) for key, array in parameters.items()}
        self.learning_rate = learning_rate
        self.anchor_weight = anchor_weight
        self.value_weight = value_weight
        self.entropy_weight = entropy_weight
        self.clip_ratio = clip_ratio
        self.max_grad_norm = max_grad_norm
        self.updates = 0

    def prepare(self, observations):
        """Cache the frozen threat's nine features alongside the 96 raw features."""
        values = np.asarray(observations, dtype=np.float32, order='C')
        if values.ndim != 2 or values.shape[1] != FEATURES or not np.isfinite(values).all():
            raise ValueError('observations must be finite batch-by-96 arrays')
        if self.threat is not None:
            risk = self.threat.predict(values)
            if not np.isfinite(risk).all():
                raise ValueError('non-finite frozen threat features')
            values = np.concatenate((values, risk), axis=-1)
        return values

    def _prepared(self, prepared):
        values = np.asarray(prepared, dtype=np.float32, order='C')
        if values.ndim != 2 or values.shape[1] != self.inputs or not np.isfinite(values).all():
            raise ValueError(f'prepared observations must be finite batch-by-{self.inputs} arrays')
        return values

    def _forward(self, prepared):
        logits, first, second = _actor_layers(prepared, self._parameters)
        values = second @ self._parameters['value.weight'] + self._parameters['value.bias']
        if not np.isfinite(logits).all() or not np.isfinite(values).all():
            raise ValueError('non-finite PPO network output')
        return logits, values, first, second

    def forward(self, prepared):
        logits, values, _, _ = self._forward(self._prepared(prepared))
        return logits, values

    def sample(self, prepared, rng):
        logits, values = self.forward(prepared)
        log_probs = _log_softmax(logits)
        if not np.isfinite(log_probs).all():
            raise ValueError('non-finite categorical log probabilities')
        cumulative = np.cumsum(np.exp(log_probs), axis=-1, dtype=np.float64)
        cutoffs = rng.random(len(logits)) * cumulative[:, -1]
        actions = np.minimum((cumulative <= cutoffs[:, None]).sum(axis=-1), logits.shape[1] - 1)
        return actions, log_probs[np.arange(len(actions)), actions], values

    def anchor_log_probs(self, prepared):
        if self._anchor is None:
            return None
        logits, _, _ = _actor_layers(self._prepared(prepared), self._anchor)
        reference = _log_softmax(logits)
        if not np.isfinite(reference).all():
            raise ValueError('non-finite anchor distribution')
        return reference

    def _differentiate(self, prepared, actions, old_log_probs, advantages, returns, *, anchor_log_probs=None):
        inputs = self._prepared(prepared)
        logits, values, first, second = self._forward(inputs)
        if self._anchor is not None and anchor_log_probs is None:
            anchor_log_probs = self.anchor_log_probs(inputs)
        metrics, d_logits, d_values = _ppo_derivatives(
            logits, values, actions, old_log_probs, advantages, returns, clip_ratio=self.clip_ratio,
            value_weight=self.value_weight, entropy_weight=self.entropy_weight, anchor_weight=self.anchor_weight,
            anchor_log_probs=anchor_log_probs,
        )
        parameters = self._parameters
        with np.errstate(over='ignore', invalid='ignore'):
            d_second = (d_logits @ parameters['4.weight'] + d_values[:, None] * parameters['value.weight'])
            d_second *= 1. - second * second
            d_first = (d_second @ parameters['2.weight']) * (1. - first * first)
            gradients = {
                '0.weight': d_first.T @ inputs, '0.bias': d_first.sum(axis=0),
                '2.weight': d_second.T @ first, '2.bias': d_second.sum(axis=0),
                '4.weight': d_logits.T @ second, '4.bias': d_logits.sum(axis=0),
                'value.weight': d_values @ second, 'value.bias': d_values.sum(keepdims=True),
            }
        if any(not np.isfinite(gradient).all() for gradient in gradients.values()):
            raise ValueError('non-finite PPO parameter gradients')
        return metrics, gradients

    def update(self, prepared, actions, old_log_probs, advantages, returns, *, anchor_log_probs=None):
        """Apply one deterministic Adam step and report the pre-update loss terms."""
        metrics, gradients = self._differentiate(prepared, actions, old_log_probs, advantages, returns,
                                                 anchor_log_probs=anchor_log_probs)
        with np.errstate(over='ignore', invalid='ignore'):
            norm = math.sqrt(sum(float(np.square(value, dtype=np.float64).sum()) for value in gradients.values()))
        if not math.isfinite(norm):
            raise ValueError('non-finite PPO gradient norm')
        scale = min(1., self.max_grad_norm / max(norm, 1e-30))
        step = self.updates + 1
        b1, b2 = .9, .999
        correction1, correction2 = 1 - b1 ** step, 1 - b2 ** step
        weights, moments, variances = {}, {}, {}
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            for key, value in self._parameters.items():
                gradient = (gradients[key] * scale).astype(value.dtype, copy=False)
                moment = b1 * self._moment[key] + (1 - b1) * gradient
                variance = b2 * self._variance[key] + (1 - b2) * gradient * gradient
                shift = self.learning_rate * (moment / correction1) / (np.sqrt(variance / correction2) + 1e-8)
                weights[key], moments[key], variances[key] = value - shift, moment, variance
        if any(not np.isfinite(value).all() for group in (weights, moments, variances) for value in group.values()):
            raise ValueError('non-finite Adam step; parameters and optimizer were left intact')
        self._parameters, self._moment, self._variance = weights, moments, variances
        self.updates = step
        return dict(metrics, grad_norm=norm, gradient_scale=scale, optimizer_steps=step)

    def export(self, path, metadata):
        actor = {key: self._parameters[key] for index in ACTOR_LAYERS
                 for key in (f'{index}.weight', f'{index}.bias')}
        write_joint_arrays(path, actor, metadata, threat=self.threat)
