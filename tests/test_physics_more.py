import math, unittest
from src.arena import Game, MapSpec, Rules, Action, Bullet
class MorePhysicsTests(unittest.TestCase):
    def test_corner_flips_both_axes(self):
        g=Game(MapSpec.open(),Rules()); g.bullets=[Bullet(5,5,-6,-6,0,10)]
        g.step([Action(),Action()])
        self.assertGreater(g.bullets[0].vx,0); self.assertGreater(g.bullets[0].vy,0)
        self.assertEqual(g.bullets[0].bounces,2)
    def test_expired_projectile_disappears(self):
        g=Game(MapSpec.open(),Rules()); g.bullets=[Bullet(180,100,0,0,0,1)]
        g.step([Action(),Action()]); self.assertEqual(g.bullets,[])
    def test_cooldown_and_ammo_cap(self):
        g=Game(MapSpec.open(),Rules(cooldown=1,max_bullets=1))
        for _ in range(3): g.step([Action(fire=True),Action()])
        self.assertEqual(g.stats[0]['shots'],1)
    def test_returning_bullet_can_hit_owner(self):
        g=Game(MapSpec.open(),Rules()); t=g.tanks[0]
        g.bullets=[Bullet(t.x,t.y,0,0,0,10,age=6)]
        g.step([Action(),Action()]); self.assertEqual(g.result,'p1'); self.assertEqual(g.stats[0]['self_hits'],1)
    def test_tank_cannot_move_through_wall(self):
        m=MapSpec('test',400,300,((100,0,110,300),),((88,150,0),(300,150,math.pi)))
        g=Game(m,Rules()); g.step([Action(move=1),Action()]); self.assertEqual(g.tanks[0].x,88)
