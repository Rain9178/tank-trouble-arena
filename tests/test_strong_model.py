import math
import unittest
from src.strong.model import World, Tank, Projectile, tank_shapes
from src.arena import Action


class StrongPhysicsTests(unittest.TestCase):
    def world(self):
        return World([Tank('a', 10, 10, 0), Tank('b', 30, 10, 0)], [], [])

    def test_motion_uses_official_units_and_heading(self):
        w=self.world();w.step([Action(1),Action()],.1)
        self.assertAlmostEqual(w.tanks[0].y,8.405,places=5)
        w=self.world();w.step([Action(-1),Action()],.1)
        self.assertAlmostEqual(w.tanks[0].y,11.28,places=5)

    def test_shot_uses_muzzle_and_hits_overlapping_enemy(self):
        w=self.world();w.tanks[1]=Tank('b',10,5.6,math.pi/2)
        p=w.shoot(0)
        self.assertAlmostEqual(p.y,7.5)
        w.step([Action(),Action()],.05)
        self.assertIn('b',w.dead)

    def test_swept_ricochet_does_not_tunnel(self):
        w=self.world();w.walls=[(0,3,40,3.8)]
        w.projectiles=[Projectile('a',10,5,0,-18)]
        w.step([Action(),Action()],.2)
        self.assertGreater(w.projectiles[0].vy,0)
        self.assertTrue(w.projectiles[0].deadly)

    def test_owner_immune_until_bounce_and_self_hit_after(self):
        w=self.world();w.projectiles=[Projectile('a',10,10,0,-18)]
        w.step([Action(),Action()],.01);self.assertNotIn('a',w.dead)
        w=self.world();w.projectiles=[Projectile('a',10,10,0,-18,deadly=True)]
        w.step([Action(),Action()],.01);self.assertIn('a',w.dead)

    def test_projectile_disappears_after_first_lethal_tank_hit(self):
        w=self.world();w.projectiles=[Projectile('a',30,13,0,-18,True)]
        w.step([Action(),Action()],.1)
        self.assertIn('b',w.dead)
        self.assertEqual(w.projectiles,[])

    def test_oriented_turret_is_in_collision_shape(self):
        self.assertEqual(len(tank_shapes(Tank('a',0,0,0))),2)
        w=self.world();w.walls=[(9,6.8,11,7)]
        w.step([Action(1),Action()],.1)
        self.assertGreater(w.tanks[0].y,9.5)

    def test_offset_is_not_automatically_a_safe_deadzone(self):
        w=self.world();w.tanks=[Tank('a',10,10,0),Tank('b',12.6,7.5,math.pi/2)]
        w.shoot(1);w.step([Action(),Action()],.1)
        self.assertNotIn('a',w.dead)
        # One geometry example does not imply a forced win; shooting side matters.
        self.assertNotIn('b',w.dead)

if __name__=='__main__': unittest.main()
