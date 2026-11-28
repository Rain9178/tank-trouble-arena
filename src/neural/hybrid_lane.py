"""Rule and neural movement fusion with an isolated headless forecast."""
from functools import partial
import math

from src.arena import Action
from src.neural.features import MOVES
from src.neural.rule_lane import RuleLanes
from src.strong.model import World
from tools.official_ai.neural_policy import NeuralAdvisor
from tools.official_ai.observation import validate_snapshot
from tools.official_ai.oracle import fresh_standard_shot_clear
from tools.official_ai.strong_policy import StrongPolicy


def forecast_action(observed, side, candidates, goal, horizon=.55):
    own = observed.tanks[side]
    start = math.dist((own.x, own.y), goal) if goal else 0.
    predictions = []
    for candidate in candidates:
        world = observed.copy()
        if candidate.fire:
            world.shoot(side)
        elapsed = 0.
        clearance = 12.
        while elapsed < horizon - 1e-9 and own.id not in world.dead:
            turn = candidate.turn if elapsed < .03 else 0
            delta = min(horizon - elapsed, .03 if turn else .05)
            pair = [Action() for _ in world.tanks]
            pair[side] = Action(candidate.move, turn)
            world.step(pair, delta)
            elapsed += delta
            tank = world.tanks[side]
            for shell in world.projectiles:
                if shell.owner != own.id or shell.deadly:
                    clearance = min(clearance, math.hypot(shell.x - tank.x, shell.y - tank.y))
        tank = world.tanks[side]
        predictions.append(dict(move=candidate.move, turn=candidate.turn, dead=own.id in world.dead,
                                angle=tank.angle, progress=start - math.dist((tank.x, tank.y), goal) if goal else 0.,
                                clearance=clearance, survival_seconds=elapsed))
    return dict(round_id=observed.round_id, test_only=False, live_unchanged=True,
                origin='isolated-headless-forecast', predictions=predictions)


class HybridPolicy:
    def __init__(self, checkpoint, *, v5_pressure=False):
        if v5_pressure:
            from tools.official_ai.native_pressure import NativePressureTactics
            self.rules = NativePressureTactics(checkpoint, threshold=.2, max_distance=12, pressure_progress=3.5)
        else:
            self.rules = StrongPolicy()
        self.advisor = NeuralAdvisor(checkpoint, blend=.25, margin=.5)
        if self.advisor.model.metadata.get('feature_mode', 'navigation') != 'navigation':
            raise ValueError('Hybrid headless lanes require a navigation checkpoint.')
        self.last = {}

    def decide(self, snapshot):
        intended = self.rules.decide(snapshot)
        self.last = dict(self.rules.last)
        if not validate_snapshot(snapshot) or len(snapshot['tanks']) != 2:
            return intended
        world = World.from_snapshot(snapshot)
        side = next(index for index, tank in enumerate(world.tanks) if tank.id == snapshot['own_id'])
        goal = self.last.get('goal')
        result = forecast_action(world, side, [Action(*move) for move in MOVES], goal)
        selected = self.advisor.choose(intended, result, snapshot, self.last)
        fire = selected.fire and fresh_standard_shot_clear(snapshot)
        if fire:
            shot = forecast_action(world, side, [selected], goal)['predictions'][0]
            fire = not shot['dead']
        if selected.turn != intended.turn:
            self.last['turn_seconds'] = .03 if selected.turn else 0.
        self.last['neural'] = self.advisor.last
        return Action(selected.move, selected.turn, fire)


def hybrid_lanes(checkpoint, period, *, v5_pressure=False):
    return RuleLanes(period, factory=partial(HybridPolicy, checkpoint, v5_pressure=v5_pressure))
