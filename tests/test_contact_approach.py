import math
import unittest
from unittest.mock import patch

from src.arena import Action
from tools.official_ai import evaluate_strong
from test_contact_gate import pinned


class ContactApproachTests(unittest.TestCase):
    def new_controller(self):
        controller = getattr(evaluate_strong, 'ContactApproachController', None)
        self.assertIsNotNone(controller, 'missing opt-in contact approach controller')
        return controller()

    def test_close_waypoint_is_a_movement_target_and_not_a_shot(self):
        controller = self.new_controller()
        self.addCleanup(controller.close)
        state = pinned()
        me, foe = state['tanks']
        me.update(x=13, y=13, angle=math.pi / 2)
        foe.update(x=43, y=20)
        with patch('src.strong.planner.Navigator.goal', return_value=(15, 13)):
            action = controller.strategy.decide(state)
        self.assertEqual(action, Action(1))
        self.assertEqual(controller.strategy.last['steering'], math.pi / 2)

    def test_final_aligned_side_approach_pushes_without_firing(self):
        controller = self.new_controller()
        self.addCleanup(controller.close)
        state = pinned()
        state['tanks'][0]['x'] = 14.7
        self.assertEqual(controller.strategy.decide(state), Action(1))
        self.assertEqual(controller.strategy.last['goal'], (10, 10))
        self.assertEqual(controller.strategy.last['mode'], 'close-side-contact')

    def test_progress_ranking_keeps_long_forecast_death_veto(self):
        controller = self.new_controller()
        self.addCleanup(controller.close)
        state = pinned()
        state['tanks'][0].update(x=13, y=13)
        calls = []

        class Reader:
            def forecast(self, own_id, choices, goal, **kwargs):
                horizon = kwargs['horizon']
                calls.append(horizon)
                return dict(round_id=state['round_id'], live_unchanged=True, predictions=[
                    dict(move=1, turn=0, dead=horizon > .2, progress=2 if horizon <= .2 else -1),
                    dict(move=0, turn=0, dead=False, progress=0),
                ])

        choices = [dict(move=1, turn=0), dict(move=0, turn=0)]
        reader = controller._reader_for(Reader(), state)
        result = reader.forecast('a', choices, (15, 13), horizon=.35)
        self.assertEqual(calls, [.35, .12])
        self.assertTrue(result['predictions'][0]['dead'])
        self.assertEqual(result['predictions'][0]['progress'], 2)

    def test_current_pose_gate_still_rejects_stale_pin_proposal(self):
        from test_reflex_controller import Reader, packet
        controller = self.new_controller()
        self.addCleanup(controller.close)
        state = pinned()
        state['round_id'] = 'r'
        state['tanks'][0]['x'] = 16
        controller.latest = packet(Action(1, 0, True))
        self.assertFalse(controller.step(Reader(), state).fire)

    def test_close_pose_search_steers_towards_contact_without_firing(self):
        from tools.official_ai.contact_pose_search import ContactPoseSearchPolicy

        state = pinned()
        state['tanks'][0]['x'] = 15.3
        policy = ContactPoseSearchPolicy()
        self.assertEqual(policy.decide(state), Action(1))
        self.assertEqual(policy.last['mode'], 'search-side-contact')

    def test_close_pose_search_leaves_danger_and_ready_pin_to_existing_policy(self):
        from tools.official_ai.contact_approach import ContactApproachPolicy
        from tools.official_ai.contact_pose_search import ContactPoseSearchPolicy

        with self.subTest('existing pin'):
            policy = ContactPoseSearchPolicy()
            self.assertEqual(policy.decide(pinned()), ContactApproachPolicy().decide(pinned()))
            self.assertEqual(policy.last['mode'], 'hold-side-pin')
        with self.subTest('incoming shell'):
            state = pinned()
            state['tanks'][0]['x'] = 15.3
            state['projectiles'] = [dict(owner='b', x=15.3, y=6, vx=0, vy=18, radius=.25)]
            policy = ContactPoseSearchPolicy()
            self.assertEqual(policy.decide(state), ContactApproachPolicy().decide(state))
            self.assertNotEqual(policy.last['mode'], 'search-side-contact')
        with self.subTest('distant shell'):
            state = pinned()
            state['tanks'][0]['x'] = 15.3
            state['projectiles'] = [dict(owner='b', x=40, y=40, vx=18, vy=0, radius=.25)]
            policy = ContactPoseSearchPolicy()
            self.assertEqual(policy.decide(state), Action(1))
            self.assertEqual(policy.last['mode'], 'search-side-contact')

    def test_pose_search_trial_uses_existing_owner_fire_gate(self):
        from tools.official_ai.candidate_identity import current
        from tools.official_ai.evaluate_strong import ContactPoseSearchController
        from tools.official_ai.trial_config import resolve_trial
        from test_reflex_controller import Reader, packet

        config = 'configs/experiments/contact-pose-search-v1.json'
        _, options, _ = resolve_trial('contact', config_path=config)
        self.assertTrue(options['contact_pose_search'])
        with self.assertRaises(ValueError):
            resolve_trial('neural', config_path=config)
        controller = ContactPoseSearchController()
        self.addCleanup(controller.close)
        state = pinned()
        state['round_id'] = 'r'
        state['tanks'][0]['x'] = 15.3
        self.assertEqual(controller.strategy.decide(state), Action(1))
        self.assertEqual(controller.strategy.last['mode'], 'search-side-contact')
        controller.latest = packet(Action(1, 0, True))
        controller.latest['angle'] = -math.pi / 2
        self.assertFalse(controller.step(Reader(), state).fire)
        identity = current('contact', config=config)['description']
        self.assertTrue(identity['effective']['contact_pose_search'])
        self.assertTrue(controller.provenance()['contact_pose_search'])
        self.assertIn('tools/official_ai/contact_pose_search.py', identity['runtime'])
