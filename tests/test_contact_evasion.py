import math
import unittest
from unittest.mock import patch

from src.arena import Action
from test_reflex_controller import snapshot
from tools.official_ai.contact_pose_search import ContactPoseSearchPolicy


class ContactEvasionTests(unittest.TestCase):
    def test_a_lethal_approach_can_be_replaced_before_enemy_shoots(self):
        from tools.official_ai.contact_evasion import ContactEvasionPolicy

        state = snapshot()
        state['tanks'][1]['angle'] = math.pi
        policy = ContactEvasionPolicy()
        policy.last = dict(mode='contact-approach', goal=(10, 10))
        with patch.object(ContactPoseSearchPolicy, 'decide', return_value=Action(1)):
            chosen = policy.decide(state)
        self.assertNotEqual(chosen, Action(1))
        self.assertFalse(chosen.fire)
        self.assertEqual(policy.last['mode'], 'evade-before-contact')

    def test_safe_approach_and_existing_pin_are_left_in_place(self):
        from tools.official_ai.contact_evasion import ContactEvasionPolicy

        state = snapshot()
        policy = ContactEvasionPolicy()
        policy.last = dict(mode='contact-approach', goal=(10, 10))
        with patch.object(ContactPoseSearchPolicy, 'decide', return_value=Action(1)):
            self.assertEqual(policy.decide(state), Action(1))
        state['tanks'][1]['angle'] = math.pi
        policy.last['mode'] = 'hold-side-pin'
        with patch.object(ContactPoseSearchPolicy, 'decide', return_value=Action(1, 0, True)):
            self.assertTrue(policy.decide(state).fire)
