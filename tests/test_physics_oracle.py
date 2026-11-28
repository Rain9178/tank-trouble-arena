import unittest
from src.arena import Action
from tools.official_ai.oracle import choose_safe
from tools.official_ai.oracle import decide_with_oracle
from tools.official_ai.oracle import fire_candidates
from tools.official_ai.oracle import choose_reflex
from tools.official_ai.strong_policy import StrongPolicy
from src.strong.planner import Planner


class OracleChoiceTests(unittest.TestCase):
    def test_fresh_physics_search_makes_progress_instead_of_reusing_old_wait(self):
        r=dict(live_unchanged=True,round_id='r',predictions=[dict(move=0,turn=0,dead=False,progress=0,clearance=5,angle=0),
               dict(move=1,turn=0,dead=False,progress=3,clearance=5,angle=0)])
        self.assertEqual(choose_reflex(Action(),r,0,round_id='r'),Action(1))

    def test_if_all_constant_actions_lose_replanning_buys_the_most_time(self):
        r=dict(live_unchanged=True,predictions=[dict(move=0,turn=0,dead=True,progress=0,survival_seconds=.05),
               dict(move=-1,turn=0,dead=True,progress=-2,survival_seconds=.3)])
        self.assertEqual(choose_safe(Action(),r),Action(-1))

    def test_hypothetical_enemy_shot_requires_available_standard_ammunition(self):
        s=dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',round_id='r',
               unsupported=[],walls=[],projectiles=[],tanks=[dict(id='a',x=10,y=25,angle=0,weapon=-1),dict(id='b',x=10,y=10,angle=0,weapon=-1)])
        self.assertEqual(fire_candidates(s),['b'])
        s['projectiles']=[dict(owner='b',x=0,y=0,vx=0,vy=18,radius=.25) for _ in range(5)]
        self.assertEqual(fire_candidates(s),[])
        s['projectiles']=[];s['tanks'][1]['weapon']=3
        self.assertEqual(fire_candidates(s),[])

    def test_alternate_turn_forecasts_use_their_own_pulse_duration(self):
        class Reader:
            choices=None
            def forecast(self,own_id,actions,goal=None,horizon=.35,enemy_fire=None):
                self.choices=actions
                return dict(round_id='r',live_unchanged=True,predictions=[dict(move=a['move'],turn=a['turn'],dead=False,progress=0) for a in actions])
        class Policy:
            planner=Planner()
            last={}
            def decide(self,snapshot):
                self.last=dict(turn_seconds=0,goal=(10,10))
                return Action(1,0)
        s=dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',round_id='r',now=1,
               unsupported=[],walls=[],projectiles=[],tanks=[dict(id='a',x=10,y=25,angle=0,weapon=-1),dict(id='b',x=10,y=10,angle=0,weapon=-1)])
        reader=Reader();decide_with_oracle(reader,Policy(),s)
        self.assertTrue(all(a['turn_seconds']>0 for a in reader.choices if a['turn']))

    def test_imminent_hit_uses_safe_alternative(self):
        a=Action(1,0,True)
        result=dict(live_unchanged=True,predictions=[dict(move=1,turn=0,dead=True,progress=3),
                    dict(move=-1,turn=0,dead=False,progress=-2)])
        self.assertEqual(choose_safe(a,result),Action(-1,0,False))

    def test_no_safety_regression_keeps_tactical_action(self):
        a=Action(1,-1,True)
        self.assertEqual(choose_safe(a,dict(live_unchanged=True,predictions=[dict(move=1,turn=-1,dead=False,progress=0)])),a)

    def test_mutated_or_unknown_world_releases_input(self):
        self.assertEqual(choose_safe(Action(1),dict(live_unchanged=False,predictions=[])),Action())

    def test_forecast_from_a_different_round_is_rejected(self):
        result=dict(round_id='old',live_unchanged=True,predictions=[dict(move=1,turn=0,dead=False)])
        self.assertEqual(choose_safe(Action(1),result,round_id='new'),Action())

if __name__=='__main__':unittest.main()
