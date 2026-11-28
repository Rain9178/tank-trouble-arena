import unittest
import time
from unittest.mock import patch
from tools.train_strong import schedule,train,episode_outcome
from tools.train_strong import episode
from src.strong.model import World,Tank,Projectile
from src.strong.planner import DEFAULT_WEIGHTS


class TrainingTests(unittest.TestCase):
    def test_training_and_evaluation_seeds_are_distinct_and_repeatable(self):
        a=schedule(71,4)
        self.assertEqual(a,schedule(71,4))
        self.assertFalse(set(a['train'])&set(a['evaluation']))

    def test_zero_budget_runs_no_games_or_selects_no_winner(self):
        result=train(seed=1,max_seconds=0,games=2)
        self.assertEqual(result['games'],[])
        self.assertIsNone(result['selected'])
        self.assertEqual(result['status'],'budget_exhausted')

    def test_kill_without_completed_finishing_window_is_censored(self):
        self.assertEqual(episode_outcome({'opponent'},False),'censored')
        self.assertEqual(episode_outcome({'opponent'},True),'win')
        self.assertEqual(episode_outcome({'opponent','candidate'},True),'draw')

    def test_late_kill_finishes_full_three_seconds_after_step_limit(self):
        world=World([Tank('candidate',10,10,0),Tank('opponent',30,10,0)],[],
                    [Projectile('candidate',30,10,0,0,True)])
        with patch('tools.train_strong.initial_world',return_value=world):
            result=episode(DEFAULT_WEIGHTS,1,'evader',[],time.monotonic()+10,max_steps=1)
        self.assertEqual(result['result'],'win')
        self.assertGreaterEqual(result['simulated_seconds'],3.15-1e-7)

if __name__=='__main__':unittest.main()
