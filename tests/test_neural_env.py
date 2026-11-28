import unittest
import numpy as np


class NeuralEnvironmentTests(unittest.TestCase):
    def env(self,n=1):
        from src.neural.fast_env import FastArena
        return FastArena(n,seed=17,layouts=[[(0,0,20,.8),(0,19.2,20,20),(0,0,.8,20),(19.2,0,20,20)]],max_seconds=12)

    def test_seed_and_feature_shape_are_reproducible(self):
        from src.neural.features import FEATURES
        a=self.env(4);b=self.env(4)
        np.testing.assert_array_equal(a.positions,b.positions)
        self.assertEqual(a.observe(0).shape,(4,FEATURES))
        self.assertTrue(np.isfinite(a.observe(0)).all())

    def test_owner_immune_until_bounce_and_shots_have_no_positive_reward(self):
        a=self.env();a.positions[0]=[[5,5],[15,15]];a.angles[:]=0
        _,reward,done,_=a.step(np.array([[9,0]]))
        self.assertLessEqual(reward[0,0],0);self.assertFalse(done[0]);self.assertTrue(a.alive[0,0])
        self.assertEqual(a.active[0].sum(),1)
        for _ in range(5):a.step(np.zeros((1,2),dtype=int))
        self.assertTrue(a.deadly[0].any())

    def test_wall_blocks_tank_and_head_on_bullet_is_removed(self):
        a=self.env();a.positions[0]=[[5,5],[5,12]];a.angles[0]=[np.pi,0]
        a.step(np.array([[9,0]]))
        for _ in range(6):a.step(np.zeros((1,2),dtype=int))
        self.assertFalse(a.alive[0,1]);self.assertEqual(a.active[0].sum(),0)
        self.assertTrue(a.alive[0,0])
        for _ in range(100):_,reward,done,info=a.step(np.zeros((1,2),dtype=int))
        self.assertTrue(done[0]);self.assertEqual(info['outcome'][0],1)
        b=self.env();b.positions[0]=[[5,3],[15,15]];b.angles[0,0]=0
        for _ in range(20):b.step(np.array([[3,0]]))
        self.assertGreaterEqual(b.positions[0,0,1],2.7)

    def test_timeout_is_censored_and_three_second_survival_is_required(self):
        a=self.env();a.max_seconds=.1
        for _ in range(2):_,r,d,i=a.step(np.zeros((1,2),dtype=int))
        self.assertTrue(d[0]);self.assertTrue(i['censored'][0]);self.assertEqual(r[0,0],0)
        b=self.env();b.alive[0,1]=False
        for _ in range(20):_,_,d,_=b.step(np.zeros((1,2),dtype=int))
        self.assertFalse(d[0]);b.alive[0,0]=False
        _,r,d,i=b.step(np.zeros((1,2),dtype=int));self.assertTrue(d[0]);self.assertEqual(i['outcome'][0],0)

    def test_navigation_routes_around_a_blocking_wall(self):
        from src.neural.fast_env import FastArena
        e=FastArena(1,layouts=[[(0,0,40,.8),(0,39.2,40,40),(0,0,.8,40),(39.2,0,40,40),(19.6,.8,20.4,30.4)]])
        e.positions[0]=[[15,15],[25,15]];e.angles[:]=0;e.update_goals(force=True)
        self.assertGreater(e.nav_goal[0,0,1],15)

    def test_feature_encoding_matches_recorded_state_and_bullets_expire(self):
        from src.neural.features import encode
        e=self.env();s=e.snapshot(0)
        np.testing.assert_allclose(encode(s,e.nav_goal[0,0]),e.observe(0)[0],atol=1e-5)
        e.active[0,0]=True;e.bullets[0,0]=[10,10];e.bullet_velocity[0,0]=0;e.age[0,0]=9.99
        e.step(np.zeros((1,2),dtype=int));self.assertFalse(e.active[0,0])

    def test_finishing_features_match_absent_enemy_in_live_snapshot(self):
        from src.neural.features import encode
        e=self.env();e.alive[0,1]=False;e.velocity[0,1]=[4,-5];e.angles[0,1]=1.2;e.active[0,5]=True
        e.bullets[0,5]=[15,15];e.bullet_velocity[0,5]=[-18,0];e.update_goals(force=True)
        expected=encode(e.snapshot(0),e.nav_goal[0,0])
        np.testing.assert_allclose(e.observe(0)[0],expected,atol=1e-5)

    def test_a_settled_winner_cannot_be_killed_by_later_steps(self):
        e=self.env();e.done[0]=True;e.outcome[0]=1;e.alive[0]=[True,False]
        e.active[0,5]=True;e.deadly[0,5]=True;e.bullets[0,5]=e.positions[0,0];e.bullet_velocity[0,5]=0
        _,r,d,i=e.step(np.zeros((1,2),dtype=int))
        self.assertTrue(e.alive[0,0]);self.assertEqual(i['outcome'][0],1);self.assertEqual(r[0,0],0)

    def test_optional_hit_trace_preserves_shooter_and_reflection(self):
        from src.neural.fast_env import FastArena

        for shooter, reflected in ((1, False), (0, True)):
            with self.subTest(shooter=shooter):
                plain = self.env()
                traced = FastArena(1, seed=17, layouts=plain.layouts, max_seconds=12, trace_hits=True)
                for env in (plain, traced):
                    env.positions[0] = [[5, 5], [15, 15]]
                    shell = shooter * 5
                    env.bullets[0, shell] = [5, 2.5]
                    env.bullet_velocity[0, shell] = [0, 18]
                    env.active[0, shell] = True
                    env.deadly[0, shell] = reflected
                _, _, _, quiet = plain.step([[0, 0]])
                _, _, _, data = traced.step([[0, 0]])
                np.testing.assert_array_equal(plain.alive, traced.alive)
                self.assertFalse(traced.alive[0, 0])
                self.assertNotIn('hits', quiet)
                self.assertEqual(len(data['hits']), 1)
                hit = data['hits'][0]
                self.assertEqual((hit['arena'], hit['shooter'], hit['victim'], hit['reflected']),
                                 (0, shooter, 0, reflected))
                self.assertEqual(traced.step([[0, 0]])[3]['hits'], [])

    def test_generated_maze_has_connected_cell_centres(self):
        from src.neural.fast_env import maze_layout
        from src.strong.planner import Navigator
        walls=maze_layout(6,4,17)
        self.assertEqual(walls,maze_layout(6,4,17));self.assertNotEqual(walls,maze_layout(6,4,18))
        nav=Navigator(walls);seen={(0,0)};todo=[(0,0)]
        while todo:
            for node in nav.edges[todo.pop()]:
                if node not in seen:seen.add(node);todo.append(node)
        self.assertEqual(len(seen),24)

    def test_close_contact_includes_both_turrets(self):
        e=self.env();e.positions[0]=[[10,5],[10,12]];e.angles[0]=[np.pi,0]
        for _ in range(15):e.step(np.array([[3,0]]))
        self.assertLess(e.positions[0,0,1],7.)

if __name__=='__main__':unittest.main()
