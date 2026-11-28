import unittest
import json
from pathlib import Path
from src.strong.model import World,Tank,Projectile
from src.strong.planner import Planner


class StrongPlannerTests(unittest.TestCase):
    def test_direct_clear_shot_fires(self):
        w=World([Tank('a',10,25,0),Tank('b',10,12,0)],[],[])
        p=Planner(horizon=.65)
        self.assertTrue(p.decide(w,0).fire)
        self.assertGreaterEqual(p.last['enemy_futures'],3)

    def test_incoming_projectile_dodges_instead_of_sitting(self):
        w=World([Tank('a',10,10,0),Tank('b',30,10,0)],[],[Projectile('b',10,3,0,18,True)])
        a=Planner(horizon=.65).decide(w,0)
        self.assertTrue(a.move or a.turn)

    def test_shot_prediction_outlasts_short_movement_search(self):
        w=World([Tank('a',10,45,0),Tank('b',10,10,0)],[],[])
        self.assertTrue(Planner(horizon=.45).decide(w,0).fire)

    def test_navigation_does_not_defer_movement_forever(self):
        s=json.loads(Path('tests/fixtures/strong-navigation-wait.json').read_text())
        w=World.from_snapshot(s);side=next(i for i,t in enumerate(w.tanks) if t.id==s['own_id'])
        a=Planner().decide(w,side)
        self.assertTrue(a.move or a.turn)

    def test_navigation_waypoint_is_stable_near_cell_boundary(self):
        w=World([Tank('a',29.9,2.8,1.57),Tank('b',5,25,0)],
                [(-.4,-.4,40.4,.4),(-.4,29.6,40.4,30.4),(-.4,-.4,.4,30.4),(39.6,-.4,40.4,30.4),(9.6,9.6,30.4,10.4)],[])
        p=Planner(horizon=.3);p.decide(w,0);first=p.last['goal']
        w.tanks[0].x=30.1;w.now=.1;p.decide(w,0)
        self.assertEqual(p.last['goal'],first)

    def test_fine_aim_uses_a_short_turn_pulse(self):
        w=World([Tank('a',10,25,-.14),Tank('b',10,10,0,locked=True)],[],[])
        p=Planner(horizon=.5);a=p.decide(w,0)
        self.assertEqual(a.turn,1)
        self.assertLess(p.last['turn_seconds'],.06)

    def test_shot_trial_keeps_already_lethal_observed_projectile(self):
        w=World([Tank('a',10,25,0),Tank('b',10,20,0,locked=True)],[],
                [Projectile('b',10,25,0,18,True)])
        result=Planner().shot_trial(w,0,__import__('src.arena',fromlist=['Action']).Action(),(10,20),0,0)
        self.assertTrue(result['loss'])
        self.assertFalse(result['win'])

    def test_dead_player_and_locked_countdown_do_nothing(self):
        w=World([Tank('a',10,10,0,locked=True),Tank('b',30,10,0)],[],[])
        a=Planner().decide(w,0);self.assertFalse(a.move or a.turn or a.fire)

    def test_decision_is_deterministic_and_does_not_modify_observation(self):
        w=World([Tank('a',10,10,0),Tank('b',30,10,0)],[],[])
        before=repr(w)
        self.assertEqual(Planner().decide(w,0),Planner().decide(w,0))
        self.assertEqual(before,repr(w))

if __name__=='__main__':unittest.main()
