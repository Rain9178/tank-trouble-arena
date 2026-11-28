import unittest

import numpy as np

from src.neural.curriculum import HardStarts
from src.neural.fast_env import FastArena
from src.neural.league import OpponentPool


class CurriculumTests(unittest.TestCase):
    def test_recent_loss_changes_draw_probability_and_fixed_sampler_ignores_it(self):
        for uniform in (False, True):
            pool = OpponentPool(result_window=4, fixed_sampling=uniform)
            for name in ('a', 'b'):
                pool.add(name)
            pool.record(['a'] * 8, [1] * 4 + [-1] * 4, [False] * 8)
            self.assertEqual(pool.members['a']['wins'], 4)
            self.assertEqual(pool.probabilities()['a'] > .5, not uniform)

    def test_restart_preserves_pre_hit_shell_and_trigger_state(self):
        arena = FastArena(1)
        hard = HardStarts(1.0, seed=71)
        arena.time[0] = 2.0
        arena.bullets[0, 0] = [17, 19]
        arena.active[0, 0] = arena.deadly[0, 0] = True
        arena.previous_fire[0, 0] = True
        hard.observe(arena)
        hard.hits([dict(arena=0, shooter=0, victim=0, time=3.0)])
        hard.settle(0, 'v5', -1, False)
        arena.active[0, 0] = False
        arena.previous_fire[0, 0] = False
        self.assertFalse(hard.restore(arena, 0, 'other'))
        self.assertTrue(hard.restore(arena, 0, 'v5'))
        self.assertTrue(arena.active[0, 0] and arena.deadly[0, 0] and arena.previous_fire[0, 0])
        np.testing.assert_array_equal(arena.bullets[0, 0], [17, 19])
        self.assertEqual(hard.report()['replayed'], {'self-hit': 1})
