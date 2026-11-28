"""Tactical v1 candidate for the local referee. Units are local units and ticks.

The forward model assumes the observed opponent stays still during its horizon.
Official-browser sensing, calibration and input adapters remain separate work.
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from .arena import Action, Game, MapSpec, Rules
from .botgeom import bank_angle, line_clear, waypoint
from .bots import act
from .replay import make_header, sha, verify


def angle_error(target, current):
    return (target - current + math.pi) % (2 * math.pi) - math.pi


class TacticalController:
    def __init__(self, horizon=18):
        self.horizon = horizon

    def decide(self, observed, side):
        """Consume visible game state through a calibrated local forward model."""
        if observed.result:
            return Action()
        me, opponent = observed.tanks[side], observed.tanks[1 - side]
        start = (me.x, me.y)
        goal = (opponent.x, opponent.y)
        level = observed.map
        rules = observed.rules
        visible = line_clear(start, goal, level.walls)
        aim = (math.atan2(opponent.y - me.y, opponent.x - me.x) if visible else
               bank_angle(start, goal, level.walls, rules.bullet_radius))
        destination = goal if visible else waypoint(start, goal, level.walls,
                                                   level.width, level.height,
                                                   rules.tank_radius)
        best = None
        for move in (0, -1, 1):
            for turn in (0, -1, 1):
                action = Action(move, turn)
                score = self.evaluate(observed, side, action, destination, aim)
                if best is None or score > best[0]:
                    best = (score, action)
        score, selected = best
        error = abs(angle_error(aim, me.angle)) if aim is not None else math.inf
        fire = (score > -500 and error < rules.turn and me.cooldown == 0 and
                self.safe_shot(observed, side, selected))
        return Action(selected.move, selected.turn, fire)

    def evaluate(self, observed, side, action, destination, aim):
        forecast = copy.deepcopy(observed)
        original = observed.tanks[side]
        minimum_clearance = 100.0
        inputs = [Action(), Action()]
        inputs[side] = action
        for _ in range(self.horizon):
            forecast.step(inputs)
            if forecast.result in ('draw', f'p{1-side}'):
                return -1000.0
            tank = forecast.tanks[side]
            for bullet in forecast.bullets:
                if bullet.owner == side and bullet.age <= 5:
                    continue
                clearance = math.hypot(tank.x - bullet.x, tank.y - bullet.y)
                minimum_clearance = min(minimum_clearance, clearance)
            if forecast.result:
                break
        tank = forecast.tanks[side]
        progress = 0.0
        if destination is not None:
            progress = (math.dist((original.x, original.y), destination) -
                        math.dist((tank.x, tank.y), destination))
        heading = abs(angle_error(aim, tank.angle)) if aim is not None else 0.0
        block_count = (forecast.stats[side]['wall_blocks'] -
                       observed.stats[side]['wall_blocks'])
        return (min(minimum_clearance, 60) * 1.5 + progress * .3 -
                heading * 4 - block_count * .8 - abs(action.turn) * .1)

    def safe_shot(self, observed, side, movement):
        forecast = copy.deepcopy(observed)
        shots_before = forecast.stats[side]['shots']
        for tick in range(min(120, forecast.rules.bullet_life)):
            inputs = [Action(), Action()]
            # Test one shot, with the selected movement in the first tick only.
            inputs[side] = Action(movement.move if tick == 0 else 0,
                                  movement.turn if tick == 0 else 0, tick == 0)
            forecast.step(inputs)
            if forecast.result:
                return forecast.result == f'p{side}'
            if tick == 0 and forecast.stats[side]['shots'] == shots_before:
                return False
        return False


def smoke_match(path, ticks):
    if path.exists():
        raise ValueError('choose a new replay filename')
    game = Game(MapSpec.named('crossroads'), Rules(timeout=ticks))
    controller = TacticalController()
    data = make_header(game.map, game.rules, bots=[
        dict(name='tactical-v1', sha256=sha(Path(__file__))),
        dict(name='geometry', sha256=sha(Path(__file__).with_name('bots.py')))])
    data.update(actions=[], hashes=[])
    decisions = []
    while not game.result:
        started = time.perf_counter()
        first = controller.decide(game, 0)
        decisions.append(time.perf_counter() - started)
        state = game.state()
        obs = dict(tanks=state['tanks'], bullets=state['bullets'], walls=game.map.walls,
                   width=game.map.width, height=game.map.height, tick=game.tick,
                   wall_blocks=[stats['wall_blocks'] for stats in game.stats])
        pair = [first, act('geometry', obs, 1)]
        game.step(pair)
        data['actions'].append([asdict(action) for action in pair])
        data['hashes'].append(game.digest())
    data['result'] = game.result
    assert verify(data) is None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        json.dump(data, output, separators=(',', ':'))
    return dict(result=game.result, ticks=game.tick, mean_decision_ms=1000*sum(decisions)/len(decisions),
                max_decision_ms=1000*max(decisions), replay=str(path), purpose='functional-smoke-only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tactical v1 local functional demonstration')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ticks', type=int, choices=range(1,301), default=120)
    args = parser.parse_args()
    print(json.dumps(smoke_match(args.out, args.ticks)))
