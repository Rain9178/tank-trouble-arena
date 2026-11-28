from concurrent.futures import Future
import unittest
from unittest.mock import Mock, patch

from src.arena import Action
from test_reflex_controller import packet, snapshot


def forecasts():
    predictions = [
        dict(move=0, turn=0, dead=False, x=10., y=25., distance=0., progress=0., clearance=8.),
        dict(move=1, turn=0, dead=False, x=10., y=17., distance=8., progress=-4., clearance=7.8),
        dict(move=1, turn=-1, dead=True, x=10., y=17., distance=8., progress=-4., clearance=8.),
        dict(move=1, turn=1, dead=False, x=10., y=17., distance=8., progress=-4., clearance=7.2),
        dict(move=-1, turn=0, dead=False, x=10., y=32., distance=7., progress=-7., clearance=8.),
    ]
    return dict(round_id='r', live_unchanged=True, test_only=False,
                predictions=[dict(row, angle=0.) for row in predictions])


class HybridCrossingTests(unittest.TestCase):
    def test_crossing_counts_as_progress_for_verified_safe_motion_only(self):
        from tools.official_ai.crossing_pressure import CrossingForecast

        original = forecasts()
        reader = Mock()
        reader.forecast.return_value = original
        result = CrossingForecast(reader, (10., 25.), 'r').forecast('a', [], (10., 23.), horizon=.55)
        reader.forecast.assert_called_once()
        self.assertEqual([p['progress'] for p in result['predictions']], [0., 2., -4., -4., -7.])
        self.assertTrue(result['predictions'][2]['dead'])
        self.assertEqual(result['predictions'][1]['clearance'], 7.8)
        self.assertEqual(original['predictions'][1]['progress'], -4.)

    def test_shot_inconsistent_round_and_test_only_forecasts_stay_unchanged(self):
        from tools.official_ai.crossing_pressure import CrossingForecast

        reader = Mock()
        original = forecasts()
        reader.forecast.return_value = original
        pressure = CrossingForecast(reader, (10., 25.), 'r')
        self.assertIs(pressure.forecast('a', [], (10., 23.), own_fire=True), original)
        original['round_id'] = 'wrong'
        self.assertIs(pressure.forecast('a', [], (10., 23.)), original)
        original.update(round_id='r', test_only=True)
        self.assertIs(pressure.forecast('a', [], (10., 23.)), original)

    def test_pressure_requires_a_new_own_shell_during_same_stall(self):
        from tools.official_ai.crossing_pressure import RecentFireStall

        tracker = RecentFireStall()
        state = snapshot()
        recent = dict(id='new', owner='a', age=.1, radius=.25, x=10, y=20, vx=0, vy=-18)
        for tick in range(1, 8):
            state['now'] = tick * .15
            self.assertFalse(tracker.observe(state))
        state['projectiles'] = [recent]
        state['now'] = 1.2
        self.assertTrue(tracker.observe(state))
        state['now'] = 1.35
        state['round_id'] = 'new'
        self.assertFalse(tracker.observe(state))

    def test_opt_in_controller_checks_a_shot_using_the_new_movement(self):
        from tools.official_ai.candidate_identity import current
        from tools.official_ai.evaluate_strong import HybridCrossingController
        from tools.official_ai.trial_config import resolve_trial

        config = 'configs/experiments/neural-native-v5-crossing.json'
        path, options, _ = resolve_trial('neural', config_path=config)
        with self.assertRaises(ValueError):
            resolve_trial('strong', config_path=config)
        with patch('tools.official_ai.reflex.ProcessPoolExecutor') as executor:
            executor.return_value.submit.side_effect = lambda *_: Future()
            controller = HybridCrossingController(model_path=path, neural_blend=options['blend'],
                                                  neural_options=options)
        self.addCleanup(controller.close)
        controller.stall.observe = Mock(return_value=True)
        controller.latest = packet(Action(fire=True))
        controller.latest['meta'] = dict(goal=(10., 23.), steering=0., weights=dict(progress=3.5))
        reader = Mock()

        def forecast(own_id, actions, goal, *, own_fire=False, **kwargs):
            if own_fire:
                return dict(round_id='r', live_unchanged=True, own_shot_tested=True,
                            predictions=[dict(actions[0], dead=True)])
            return forecasts()

        reader.forecast.side_effect = forecast
        self.assertEqual(controller.step(reader, snapshot()), Action(1))
        expected = current('neural', config=config)['description']
        self.assertTrue(expected['effective']['crossing_pressure'])
        self.assertIn('tools/official_ai/crossing_pressure.py', expected['runtime'])
        self.assertTrue(controller.provenance()['crossing_pressure'])
        motion, shot = reader.forecast.call_args_list
        self.assertFalse(motion.kwargs['own_fire'])
        self.assertTrue(shot.kwargs['own_fire'])
        self.assertEqual(shot.args[1][0]['move'], 1)
