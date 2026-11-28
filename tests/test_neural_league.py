import unittest
import numpy as np


class OpponentPoolTests(unittest.TestCase):
    def test_rule_imitation_keeps_only_finished_teacher_wins(self):
        from src.neural.league import ExpertExamples

        samples=ExpertExamples(capacity=3)
        states=np.arange(4*96,dtype=np.float32).reshape(4,96)
        for lane,state in enumerate(states):
            samples.capture(lane,state,lane+9)
        samples.settle([0,1,2],[-1,1,-1],[False,False,True])
        self.assertEqual(len(samples),1)
        xx,yy=samples.sample(np.random.default_rng(7),5)
        np.testing.assert_array_equal(xx,states[0:1])
        np.testing.assert_array_equal(yy,[9])
        samples.settle([3],[-1],[False])
        self.assertEqual(len(samples),2)

    def test_smoke_requires_learning_settlement_consistent_pool_and_loadable_model(self):
        from src.neural.league import training_smoke_ok
        good=dict(updates=1,episodes=2,settled_episodes=1,pool_stats_match=True,model_loadable=True)
        self.assertTrue(training_smoke_ok(good))
        for key,value in (('updates',0),('settled_episodes',0),('pool_stats_match',False),('model_loadable',False)):
            self.assertFalse(training_smoke_ok(dict(good,**{key:value})))

    def test_harder_opponent_gets_more_probability_but_everyone_keeps_floor(self):
        from src.neural.league import OpponentPool
        pool=OpponentPool(seed=17);pool.add('easy',protected=True);pool.add('hard',protected=True)
        pool.record(['easy']*20+[ 'hard']*20,[1]*20+[-1]*20,[False]*40)
        p=pool.probabilities();self.assertAlmostEqual(sum(p.values()),1)
        self.assertGreater(p['hard'],p['easy']);self.assertGreaterEqual(p['easy'],.25)
        self.assertEqual(len(pool.assign(30)),30)

    def test_censored_episode_does_not_become_a_draw_or_a_loss(self):
        from src.neural.league import OpponentPool
        pool=OpponentPool(seed=3);pool.add('foe')
        pool.record(['foe']*4,[1,-1,0,0],[False,False,False,True])
        row=pool.report()['members']['foe']
        self.assertEqual((row['wins'],row['losses'],row['draws'],row['censored']),(1,1,1,1))
        self.assertAlmostEqual(row['score_rate'],.5)

    def test_bounded_history_never_evicts_active_or_protected_member(self):
        from src.neural.league import OpponentPool
        pool=OpponentPool(capacity=3);pool.add('fixed',protected=True);pool.add('h1');pool.add('h2')
        self.assertTrue(pool.add('h3',in_use={'h1'}));self.assertEqual(set(pool.members),{'fixed','h1','h3'})
        self.assertFalse(pool.add('h4',in_use={'h1','h3'}));self.assertEqual(len(pool.members),3)
        self.assertTrue(any(e['event']=='evicted' and e['name']=='h2' for e in pool.events))

    def test_seeded_assignments_reproduce_without_adapting_from_unfinished_games(self):
        from src.neural.league import OpponentPool
        a=OpponentPool(seed=71);b=OpponentPool(seed=71)
        for p in (a,b):p.add('one');p.add('two')
        self.assertEqual(a.assign(64),b.assign(64))
        self.assertEqual(sum(r['selections'] for r in a.members.values()),64)
        self.assertEqual(sum(r['wins']+r['losses']+r['draws'] for r in a.members.values()),0)

    def test_assignment_cap_counts_existing_episodes(self):
        from src.neural.league import OpponentPool
        pool=OpponentPool(seed=13)
        pool.add('rule')
        pool.add('frozen')
        picked=pool.assign(60,limits={'rule':2},active=['rule'])
        self.assertLessEqual(picked.count('rule'),1)
        self.assertEqual(sum(r['selections'] for r in pool.members.values()),60)

    def test_rule_lane_replans_and_pulses_fire_only_once(self):
        from src.neural.rule_lane import RuleLanes
        from src.arena import Action
        from src.neural.features import MOVES
        class Policy:
            last={'turn_seconds':.03}
            def decide(self, snapshot):return Action(1,-1,True)
        rules=RuleLanes(period=4,factory=Policy)
        status=lambda: {'tanks':[{'id':'a'},{'id':'b'}]}
        idx=lambda move,turn:MOVES.index((move,turn))
        actions=[rules.action(0,status) for _ in range(5)]
        self.assertEqual(actions,[idx(1,-1)+9,idx(1,0),idx(1,0),idx(1,0),idx(1,-1)+9])
        rules.reset([0])
        self.assertEqual(rules.action(0,status),idx(1,-1)+9)
        self.assertEqual(rules.decisions,3)


if __name__=='__main__':unittest.main()
