import unittest
from src.arena import Game, MapSpec, Rules, Action, Bullet
from src.maps import validate
class PhysicsEdges(unittest.TestCase):
    def test_simultaneous_hits_draw_independent_of_bullet_order(self):
        for reverse in (False,True):
            g=Game(MapSpec.open(),Rules())
            a,b=g.tanks
            bullets=[Bullet(a.x,a.y,0,0,1,50,age=6),Bullet(b.x,b.y,0,0,0,50,age=6)]
            g.bullets=bullets[::-1] if reverse else bullets
            g.step([Action(),Action()])
            self.assertEqual(g.result,'draw')
    def test_projectile_cannot_cross_wall_at_high_speed(self):
        m=MapSpec('wall',400,300,((195,0,205,300),),((50,30,0),(350,30,0)))
        g=Game(m,Rules()); g.bullets=[Bullet(180,150,60,0,0,10)]
        g.step([Action(),Action()])
        self.assertLess(g.bullets[0].x,195)
        self.assertLess(g.bullets[0].vx,0)
    def test_named_maps_have_valid_connected_spawns(self):
        for name in ('open','crossroads','corridor'):
            self.assertTrue(validate(MapSpec.named(name)),name)
    def test_separated_spawns_fail_connectivity(self):
        m=MapSpec('split',400,300,((195,0,205,300),),((50,150,0),(350,150,0)))
        self.assertFalse(validate(m))
