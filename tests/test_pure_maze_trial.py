"""The experimental route feature must not become a runtime action override."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.arena import Action
from test_neural_data import snapshot
from tools.official_ai.pure_maze import PureMazePolicy


class PureMazeTrialTests(unittest.TestCase):
    def test_occluded_observation_uses_learned_waypoint_but_network_selects_fire(self):
        policy = PureMazePolicy.__new__(PureMazePolicy)
        policy.route = Mock()
        policy.route.waypoint.return_value = (5, 15)
        policy.model = Mock()
        policy.model.predict.return_value = np.eye(18, dtype=np.float32)[12]
        policy.sha256 = 'combat'
        policy.route_sha256 = 'route'
        state = snapshot()
        state['walls'].append([(9, 0), (11, 0), (11, 10), (9, 10)])
        with patch('tools.official_ai.pure_maze.encode', return_value=np.zeros(96)) as encode:
            self.assertEqual(policy.step(None, state), Action(1, 0, True))
            encode.assert_called_once_with(state, (5, 15))
        self.assertFalse(policy.last['physics_shield'])

    def test_visible_enemy_and_invalid_observation_do_not_call_router(self):
        policy = PureMazePolicy.__new__(PureMazePolicy)
        policy.route = Mock(side_effect=AssertionError('unexpected route'))
        policy.route.waypoint.side_effect = AssertionError('unexpected route')
        policy.model = Mock()
        policy.model.predict.return_value = np.eye(18, dtype=np.float32)[1]
        policy.sha256 = 'combat'
        policy.route_sha256 = 'route'
        self.assertEqual(policy.step(None, snapshot()), Action(0, -1, False))
        self.assertEqual(policy.step(None, None), Action())
