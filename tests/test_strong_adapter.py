import unittest
from tools.official_ai.strong_policy import StrongPolicy
from tools.official_ai.controls import keys_for,dispatch
from src.arena import Action


class StrongAdapterTests(unittest.TestCase):
    def test_recorded_action_matches_stale_suppression_and_cannon_release(self):
        class Keyboard:
            def up(self,key):pass
            def down(self,key):pass
        class Page:
            keyboard=Keyboard()
            def wait_for_timeout(self,ms):pass
        held,record=dispatch(Page(),{'ArrowUp'},Action(1,0,True),-1,0,0,clock=lambda:.4)
        self.assertEqual(record['effective_action'],dict(move=0,turn=0,fire=False))
        self.assertEqual(record['suppression'],'stale')
        held,record=dispatch(Page(),{'Space'},Action(fire=True),-1,0,0,clock=lambda:.1)
        self.assertFalse(record['effective_action']['fire'])
        self.assertEqual(record['events'][0]['type'],'up')

    def test_default_cannon_pulses_but_gatling_holds(self):
        self.assertNotIn('Space',keys_for(Action(fire=True),{'Space'},-1))
        self.assertIn('Space',keys_for(Action(fire=True),{'Space'},5))

    def test_special_weapon_does_not_freeze_the_tank(self):
        s=dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',
               round_id='r',now=10,walls=[],projectiles=[],unsupported=[],
               tanks=[dict(id='a',x=10,y=25,angle=0,weapon=0),dict(id='b',x=10,y=10,angle=0,weapon=-1)])
        a=StrongPolicy().decide(s)
        self.assertTrue(a.move or a.turn or a.fire)
        self.assertTrue(a.fire)

    def test_last_survivor_keeps_evading_own_ricochet(self):
        s=dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',
               round_id='r',now=10,walls=[],unsupported=[],tanks=[dict(id='a',x=10,y=10,angle=0,weapon=-1)],
               projectiles=[dict(id='b',owner='a',type=-1,x=3,y=10,vx=18,vy=0,deadly=True,age=1,radius=.25)])
        a=StrongPolicy().decide(s)
        self.assertTrue(a.move or a.turn)
        self.assertFalse(a.fire)

    def test_unknown_weapon_never_fires_and_mine_respects_upgrade_guard(self):
        for weapon in (999,4):
            s=dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',
                   round_id='r',now=10,walls=[],projectiles=[],unsupported=['upgrade'] if weapon==4 else [],upgrades=[{'type':2}] if weapon==4 else [],
                   tanks=[dict(id='a',x=10,y=15,angle=0,weapon=weapon),dict(id='b',x=10,y=10,angle=0,weapon=-1)])
            self.assertFalse(StrongPolicy().decide(s).fire)


if __name__=='__main__':unittest.main()
