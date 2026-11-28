from copy import deepcopy
import unittest


class LeagueHybridTests(unittest.TestCase):
    def test_headless_forecast_is_isolated_and_compares_every_action(self):
        from src.neural.fast_env import FastArena
        from src.neural.features import MOVES
        from src.neural.hybrid_lane import forecast_action
        from src.arena import Action
        from src.strong.model import World

        state = FastArena(1, seed=39).snapshot()
        world = World.from_snapshot(state)
        before = deepcopy(world)
        result = forecast_action(world, 0, [Action(*move) for move in MOVES], goal=(30, 20), horizon=.18)
        self.assertEqual(world, before)
        self.assertEqual(tuple((row['move'], row['turn']) for row in result['predictions']), MOVES)
        self.assertTrue(all(row['survival_seconds'] <= .18 + 1e-9 for row in result['predictions']))


if __name__ == '__main__':
    unittest.main()
