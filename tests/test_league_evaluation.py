import unittest

import numpy as np


class LeagueEvaluationTests(unittest.TestCase):
    def test_league_replay_reconstructs_the_frozen_start_and_actions(self):
        from tools.evaluate_league_neural import paired_games, verify_league_replay

        controller = lambda: (lambda env, side, rng, lanes: np.zeros(len(lanes), np.int64))
        recording = {}
        paired_games(controller, controller, [(637, 719, 5, 4)], 1, .2, replay=recording)
        self.assertTrue(verify_league_replay(recording))
        recording['state_hashes'][-1] = 'broken'
        self.assertFalse(verify_league_replay(recording))

    def test_step_can_skip_observation_without_changing_physics(self):
        from src.neural.fast_env import FastArena, maze_layout
        from tools.evaluate_neural_sim import state_hash

        options = dict(batch=2, seed=31, layouts=[maze_layout(seed=89)], trace_hits=True)
        normal, no_read = FastArena(**options), FastArena(**options)
        for action in (np.array([[12, 3], [4, 11]]), np.array([[4, 0], [6, 12]])):
            displayed, score, done, _ = normal.step(action)
            unused, other_score, other_done, _ = no_read.step(action, return_observation=False)
            self.assertIsNone(unused)
            self.assertEqual(displayed.shape, (2, 96))
            self.assertEqual(state_hash(normal), state_hash(no_read))
            np.testing.assert_array_equal(score, other_score)
            np.testing.assert_array_equal(done, other_done)

    def test_shared_maze_routes_cache_equal_topology_and_goal(self):
        from src.neural.league_inputs import SharedMazeRoute

        class Router:
            calls = 0

            def predict(self, topology, goal):
                self.calls += 1
                return np.repeat([goal], len(topology))

        router = Router()
        shared = SharedMazeRoute(router, capacity=2)
        topology = np.array([[2, 1]], dtype=np.int64)
        self.assertEqual(shared.predict(topology, 1).tolist(), [1])
        self.assertEqual(shared.predict(topology.copy(), 1).tolist(), [1])
        self.assertEqual(shared.predict(topology, 2).tolist(), [2])
        self.assertEqual(router.calls, 2)

    def test_route_dependency_must_match_and_plain_actors_remain_supported(self):
        from src.neural.league_inputs import required_route

        self.assertIsNone(required_route({}, {'sha256': 'supplied'}))
        with self.assertRaisesRegex(ValueError, 'maze route'):
            required_route({'route_model_sha256': 'expected'}, None)
        with self.assertRaisesRegex(ValueError, 'maze route'):
            required_route({'route_model_sha256': 'expected'}, {'sha256': 'wrong'})
        self.assertEqual(required_route({'route_model_sha256': 'expected'}, {'sha256': 'expected'}), 'expected')

    def test_paired_games_reuse_each_spawn_and_match_censoring(self):
        from tools.evaluate_league_neural import paired_games

        starts = {'machine': [], 'opponent': []}
        def controller(name):
            def act(arena, side, rng, lanes):
                if not returns[name]:
                    starts[name].append((side, arena.positions.copy(), arena.angles.copy()))
                    returns[name] = True
                return np.zeros(len(lanes), dtype=np.int64)
            return act

        def factory(name):
            returns[name] = False
            return controller(name)

        returns = {}
        games = paired_games(lambda: factory('machine'), lambda: factory('opponent'),
                             scenarios=[(294, 7001, 5, 4)], width=1, max_seconds=.15)
        self.assertEqual([(game['side'], game['outcome']) for game in games],
                         [(0, 'censored'), (1, 'censored')])
        self.assertEqual([start[0] for start in starts['machine']], [0, 1])
        np.testing.assert_array_equal(starts['machine'][0][1], starts['machine'][1][1])
        np.testing.assert_array_equal(starts['machine'][0][2], starts['machine'][1][2])

    def test_summary_keeps_timeouts_out_of_settled_score(self):
        from tools.evaluate_league_neural import summarize

        score = summarize([dict(outcome=outcome, seconds=time) for outcome, time in
                           [('win', 5), ('loss', 22), ('draw', 16), ('censored', 40), ('unfinished', 2)]])
        self.assertEqual((score['wins'], score['losses'], score['draws'], score['censored'], score['unfinished']),
                         (1, 1, 1, 1, 1))
        self.assertEqual(score['settled_score'], .5)
        self.assertEqual(score['seconds_to_win_median'], 5)
        self.assertEqual(score['exposure_seconds'], 85)

    def test_known_shell_hit_is_attributed_to_the_actor_on_both_sides(self):
        from unittest.mock import patch
        from tools.evaluate_league_neural import paired_games, starting_arena

        def controlled(scenarios, seconds):
            arena = starting_arena(scenarios, seconds)
            arena.walls.fill(1e5)
            arena.positions[:] = [[[15, 15], [23, 15]]]
            arena.angles[:] = [[np.pi / 2, -np.pi / 2]]
            return arena

        shoot = lambda: (lambda env, side, rng, lanes: 9 * (env.time[lanes] == 0).astype(np.int64))
        wait = lambda: (lambda env, side, rng, lanes: np.zeros(len(lanes), np.int64))
        with patch('tools.evaluate_league_neural.starting_arena', controlled):
            games = paired_games(shoot, wait, [(91, 92, 5, 4)], 1, 4)
        self.assertEqual([game['outcome'] for game in games], ['win', 'win'])
        self.assertEqual([game['enemy_hits'] for game in games], [[1, 0], [1, 0]])


if __name__ == '__main__':
    unittest.main()
