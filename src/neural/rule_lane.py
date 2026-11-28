"""Run the current tactical rule policy in bounded headless opponent lanes."""
import math

from src.neural.features import MOVES


class RuleLanes:
    def __init__(self, period=5, *, factory=None):
        if type(period) is not int or period < 1:
            raise ValueError('rule decision period must be positive')
        if factory is None:
            from tools.official_ai.strong_policy import StrongPolicy
            factory = StrongPolicy
        self.period = period
        self.factory = factory
        self.lanes = {}
        self.decisions = 0

    def reset(self, indices):
        for index in indices:
            self.lanes.pop(index, None)

    def action(self, index, snapshot):
        if index not in self.lanes:
            self.lanes[index] = dict(policy=self.factory(), remaining=0, turns=0, action=None)
        lane = self.lanes[index]
        fire = False
        if lane['remaining'] == 0:
            policy = lane['policy']
            state = snapshot()
            action = policy.decide(state)
            lane['action'] = action
            lane['remaining'] = self.period
            seconds = policy.last.get('turn_seconds', .03)
            lane['turns'] = min(self.period, math.ceil(max(0., seconds) / .03)) if action.turn else 0
            fire = action.fire and len(state['tanks']) == 2
            self.decisions += 1
        action = lane['action']
        turn = action.turn if lane['turns'] else 0
        lane['turns'] = max(0, lane['turns'] - 1)
        lane['remaining'] -= 1
        return MOVES.index((action.move, turn)) + 9 * fire
