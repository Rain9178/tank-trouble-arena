import unittest
from src.bots import act
class BotTests(unittest.TestCase):
    def test_geometry_navigates_around_blocking_wall(self):
        obs=dict(tanks=[dict(x=50,y=50,angle=0),dict(x=150,y=50,angle=0)],bullets=[],walls=((90,0,110,140),),width=200,height=200,tick=0,wall_blocks=[0,0])
        a=act('geometry',obs,0)
        self.assertFalse(a.fire)
        self.assertEqual(a.turn,1)
