import json
import math
from pathlib import Path
import unittest

from src.arena import Action, Game, MapSpec
from src.replay import reconstruct
from src.classic.levels import CELL, CLASSIC_RULES, LEVELS
from src.classic.session import Series, keys_to_action, verify_series


class ClassicTests(unittest.TestCase):
    def test_mazes_allow_tank_through_each_opening(self):
        self.assertEqual(len({level.walls for level in LEVELS}), 3)
        for level in LEVELS:
            game = Game(level, CLASSIC_RULES)
            for x, y, _ in level.spawns:
                self.assertFalse(game.blocked(x, y, CLASSIC_RULES.tank_radius))
            self.assertTrue(game.blocked(3, 32, CLASSIC_RULES.bullet_radius))
            cells = {(x, y) for x in range(8) for y in range(5)}
            reached = {(0, 0)}
            pending = [(0, 0)]
            while pending:
                x, y = pending.pop()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    neighbor = (x + dx, y + dy)
                    if neighbor not in cells - reached:
                        continue
                    if all(not game.blocked((x + .5) * CELL + dx * step,
                                            (y + .5) * CELL + dy * step,
                                            CLASSIC_RULES.tank_radius)
                           for step in range(CELL + 1)):
                        reached.add(neighbor)
                        pending.append(neighbor)
            self.assertEqual(reached, cells, level.name)

    def test_two_players_use_separate_held_keys(self):
        keys = {"w", "a", "space", "down", "right", "return"}
        self.assertEqual(keys_to_action(keys, 0), Action(1, -1, True))
        self.assertEqual(keys_to_action(keys, 1), Action(-1, 1, True))

    def test_round_commits_once_and_replays(self):
        series = Series("duel", 0)
        while not series.game.result:
            series.step((Action(), Action()))
        previous = series.game
        self.assertEqual(series.scores, [0, 0])
        self.assertEqual(len(series.rounds), 1)
        self.assertIsNone(verify_series(series.freeze()))
        series.next_round()
        self.assertIsNot(series.game, previous)
        self.assertEqual(series.game.tick, 0)
        self.assertNotEqual(series.game.map.name, previous.map.name)


    def test_recorded_bank_hits_and_first_divergence(self):
        path = Path(__file__).resolve().parents[1] / "replays" / "classic" / "ricochet-series.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["scores"], [3, 2])
        self.assertEqual(len(data["rounds"]), 5)
        self.assertIsNone(verify_series(data))
        for trace, bounces in zip(data["rounds"], (3, 11, 12, 3, 11)):
            game = reconstruct(trace)
            projectile = None
            for pair in trace["actions"]:
                game.step([Action(**entry) for entry in pair])
                if game.bullets:
                    projectile = game.bullets[0]
            self.assertEqual(projectile.bounces, bounces)
            winner = int(game.result[1])
            self.assertEqual(projectile.owner, winner)
            self.assertEqual(game.stats[winner]["self_hits"], 0)
        data["rounds"][1]["actions"][2][0]["move"] = -1
        self.assertEqual(verify_series(data), (2, 3))

    def test_near_wall_shot_cannot_cross_wall(self):
        game = Game(LEVELS[0], CLASSIC_RULES)
        tank = game.tanks[0]
        tank.x = 240
        game.step((Action(fire=True), Action()))
        bullet = game.bullets[0]
        for _ in range(10):
            if game.result:
                break
            game.step((Action(), Action()))
            self.assertLess(bullet.x, 253)
        self.assertGreater(bullet.bounces, 0)


    def test_classic_round_holds_five_active_projectiles(self):
        level = MapSpec("cap fixture", 1800, 600, (), ((100, 100, 0), (1600, 400, math.pi)))
        game = Game(level, CLASSIC_RULES)
        for _ in range(1 + 5 * CLASSIC_RULES.cooldown):
            game.step((Action(fire=True), Action()))
        self.assertEqual(game.stats[0]["shots"], 5)
        self.assertEqual(len(game.bullets), 5)

    def test_classic_round_treats_same_tick_hits_as_draw(self):
        level = MapSpec("draw fixture", 400, 300, (), ((100, 100, 0), (150, 100, math.pi)))
        game = Game(level, CLASSIC_RULES)
        game.step((Action(fire=True), Action(fire=True)))
        for _ in range(30):
            if game.result:
                break
            game.step((Action(), Action()))
        self.assertEqual(game.result, "draw")
