import math
import unittest
from copy import deepcopy
from test_neural_data import snapshot
from src.arena import Action


def pinned():
    state=snapshot();state['walls']=[]
    state['tanks'][0].update(x=14.2,y=10,angle=-math.pi/2)
    state['tanks'][1].update(x=10,y=10,angle=0)
    return state


class ContactGateTests(unittest.TestCase):
    def test_a_safe_forward_hold_is_preferred_over_retreating_out_of_a_pin(self):
        from tools.official_ai.contact_policy import ContactPolicy
        from tools.official_ai.oracle import choose_reflex
        state=pinned();policy=ContactPolicy();intent=policy.decide(state)
        me=state['tanks'][0];goal=policy.last['goal'];predictions=[]
        for move,x,clearance in ((0,14.2,3),(1,14.15,3),(-1,16,8)):
            progress=math.dist((me['x'],me['y']),goal)-math.dist((x,10),goal)
            predictions.append(dict(move=move,turn=0,dead=False,progress=progress,clearance=clearance,angle=-math.pi/2))
        forecast=dict(round_id=state['round_id'],live_unchanged=True,test_only=False,predictions=predictions)
        chosen=choose_reflex(intent,forecast,policy.last['steering'],state['round_id'],policy.last['weights'])
        self.assertEqual(chosen.move,1,'already-pinned safe motion should sustain contact instead of maximizing empty clearance')

    def test_side_contact_needs_stable_dwell_and_resets_on_distance_or_round(self):
        from tools.official_ai.contact_gate import ContactFireGate
        now=[0.];gate=ContactFireGate(clock=lambda:now[0]);state=pinned()
        self.assertFalse(gate.check(state));now[0]=.25;self.assertTrue(gate.check(state))
        state['tanks'][0]['x']=20;now[0]=.3;self.assertFalse(gate.check(state))
        state=pinned();now[0]=.4;self.assertFalse(gate.check(state));now[0]=.65;self.assertTrue(gate.check(state))
        state['round_id']='new';self.assertFalse(gate.check(state))

    def test_front_to_front_and_unaligned_close_tanks_are_not_a_pin(self):
        from tools.official_ai.contact_gate import ContactFireGate
        for change in ('front','aim'):
            now=[0.];gate=ContactFireGate(clock=lambda:now[0]);state=pinned()
            if change=='front':state['tanks'][1]['angle']=math.pi/2
            else:state['tanks'][0]['angle']=0
            self.assertFalse(gate.check(state));now[0]=1;self.assertFalse(gate.check(state))

    def test_ordinary_fallback_cannot_shoot_at_a_distance(self):
        from unittest.mock import patch
        from tools.official_ai.contact_policy import ContactPolicy
        state=pinned();state['tanks'][0]['x']=30
        with patch('tools.official_ai.contact_policy.StrongPolicy.decide',return_value=Action(1,0,True)):
            self.assertFalse(ContactPolicy().decide(state).fire)

    def test_contact_hunts_from_distance_instead_of_waiting_for_a_normal_shot(self):
        from unittest.mock import patch
        from tools.official_ai.contact_policy import ContactPolicy
        state=pinned();state['tanks'][0]['x']=30
        with patch('tools.official_ai.contact_policy.StrongPolicy.decide',return_value=Action(0,0,True)):
            action=ContactPolicy().decide(state)
            self.assertEqual(action.move,1);self.assertFalse(action.fire)

    def test_a_departing_shell_does_not_cancel_contact_but_an_incoming_one_does(self):
        from tools.official_ai.contact_policy import contact_goal
        state=pinned();state['projectiles']=[dict(owner='b',x=14.2,y=5,vx=0,vy=-18,radius=.25,age=0,deadly=False)]
        self.assertIsNotNone(contact_goal(state))
        state['projectiles'][0]['vy']=18;self.assertIsNone(contact_goal(state))

    def test_aligned_side_contact_can_propose_a_shot_for_the_owner_gate(self):
        from unittest.mock import patch
        from tools.official_ai.contact_policy import ContactPolicy
        with patch('tools.official_ai.contact_policy.StrongPolicy.decide',return_value=Action()):
            self.assertTrue(ContactPolicy().decide(pinned()).fire)

    def test_input_owner_rechecks_pose_despite_a_cached_fire_packet(self):
        from tools.official_ai.reflex import ReflexController
        from test_reflex_controller import Reader,packet
        class Tactical:
            last={}
            def decide(self,state):return Action()
        state=pinned();state['tanks'][0].update(x=20,angle=0);state['round_id']='r'
        controller=ReflexController(Tactical(),variant='contact')
        try:
            controller.latest=packet(Action(0,0,True))
            self.assertFalse(controller.step(Reader(),state).fire)
        finally:controller.close()


if __name__=='__main__':unittest.main()
