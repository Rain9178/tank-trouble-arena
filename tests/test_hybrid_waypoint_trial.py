"""A near waypoint may improve movement ranking without weakening the shield."""
import unittest
from unittest.mock import Mock

from tools.official_ai import evaluate_strong
from test_reflex_controller import snapshot


class HybridWaypointTrialTests(unittest.TestCase):
    def test_only_far_enemy_waypoints_get_a_short_progress_score(self):
        cls = getattr(evaluate_strong, 'HybridWaypointController', None)
        self.assertIsNotNone(cls, 'hybrid waypoint trial is unavailable')

        class Reader:
            def __init__(self):
                self.horizons = []

            def forecast(self, own_id, choices, goal, **kwargs):
                horizon = kwargs['horizon']
                self.horizons.append(horizon)
                return dict(live_unchanged=True, test_only=False, round_id='r', predictions=[
                    dict(move=0, turn=0, dead=False, clearance=8, progress=0),
                    dict(move=1, turn=0, dead=horizon > .2, clearance=1, progress=2 if horizon <= .2 else -1),
                ])

        state = snapshot()
        reader = Reader()
        predictions = cls._reader_for(reader, state).forecast('a', [], (10, 23), horizon=.55)['predictions']
        self.assertEqual(reader.horizons, [.55, .12])
        self.assertEqual(predictions[1]['progress'], 2)
        self.assertTrue(predictions[1]['dead'])
        self.assertEqual(predictions[1]['clearance'], 1)

        state['tanks'][1]['y'] = 19
        self.assertIs(cls._reader_for(reader, state), reader)
        state['tanks'][1]['y'] = 10
        state['unsupported'] = ['trap']
        self.assertIs(cls._reader_for(reader, state), reader)

    def test_shot_forecast_keeps_original_horizon(self):
        cls = getattr(evaluate_strong, 'HybridWaypointController', None)
        self.assertIsNotNone(cls, 'hybrid waypoint trial is unavailable')
        state = snapshot()
        reader = Mock()
        cls._reader_for(reader, state).forecast('a', [], (10, 23), horizon=.55, own_fire=True)
        reader.forecast.assert_called_once_with('a', [], (10, 23), horizon=.55, own_fire=True)
