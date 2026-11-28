import unittest
from src.arena import Game, Rules, Action, MapSpec, Bullet

class ArenaTests(unittest.TestCase):
    def test_head_on_shot_hits(self):
        g = Game(MapSpec.open(), Rules(timeout=300))
        g.tanks[0].x, g.tanks[0].y, g.tanks[0].angle = 100, 100, 0
        g.tanks[1].x, g.tanks[1].y = 200, 100
        for i in range(100):
            g.step([Action(fire=i == 0), Action()])
            if g.result: break
        self.assertEqual(g.result, 'p0')

    def test_timeout_is_draw(self):
        g = Game(MapSpec.open(), Rules(timeout=2))
        g.step([Action(), Action()]); g.step([Action(), Action()])
        self.assertEqual(g.result, 'timeout')

    def test_equal_actions_produce_equal_hashes(self):
        a, b = Game(MapSpec.open(), Rules()), Game(MapSpec.open(), Rules())
        for _ in range(20):
            a.step([Action(move=1, turn=1), Action(fire=True)])
            b.step([Action(move=1, turn=1), Action(fire=True)])
            self.assertEqual(a.digest(), b.digest())

    def test_bullet_bounces_off_wall(self):
        g = Game(MapSpec.open(), Rules())
        g.bullets = [Bullet(10, 120, -12, 0, 0, 100)]
        g.step([Action(), Action()])
        self.assertGreater(g.bullets[0].vx, 0)

if __name__ == '__main__': unittest.main()

