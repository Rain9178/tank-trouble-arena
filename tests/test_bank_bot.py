import math, unittest
from src.bots import act
from src.botgeom import bank_angle
class BankBotTests(unittest.TestCase):
    def test_geometry_aims_and_fires_at_unobstructed_bank(self):
        walls=((90,0,110,90),(0,160,200,170))
        angle=bank_angle((50,50),(150,50),walls)
        self.assertIsNotNone(angle)
        obs=dict(tanks=[dict(x=50,y=50,angle=angle),dict(x=150,y=50,angle=0)],bullets=[],walls=walls,width=200,height=200,tick=0,wall_blocks=[0,0])
        self.assertTrue(act('geometry',obs,0).fire)
    def test_bank_solution_hits_in_real_referee(self):
        from src.arena import Game, MapSpec, Rules, Action
        walls=((90,0,110,90),(0,160,200,170))
        angle=bank_angle((50,50),(150,50),walls)
        g=Game(MapSpec('bank',200,200,walls,((50,50,angle),(150,50,0))),Rules(timeout=200))
        for t in range(100):
            g.step([Action(fire=t==0),Action()])
            if g.result: break
        self.assertEqual(g.result,'p0')
    def test_dodge_overrides_bank_aim(self):
        walls=((90,0,110,90),(0,160,200,170))
        angle=bank_angle((50,50),(150,50),walls)
        obs=dict(tanks=[dict(x=50,y=50,angle=angle),dict(x=150,y=50,angle=0)],bullets=[dict(x=40,y=50,vx=6,vy=0)],walls=walls,width=200,height=200,tick=0,wall_blocks=[0,0])
        a=act('geometry',obs,0)
        self.assertEqual(a.move,-1)
        self.assertFalse(a.fire)
