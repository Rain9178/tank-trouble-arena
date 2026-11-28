import tempfile
import unittest
from pathlib import Path


class LocalLeaderboardTests(unittest.TestCase):
    def test_humans_and_ai_share_one_rating_order_and_elo_is_zero_sum(self):
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            board=LocalLeaderboard(Path(directory)/'board.sqlite')
            human=board.register('同一个昵称','human');ai=board.register('同一个昵称','ai',model_id='model-v1')
            self.assertNotEqual(human,ai)
            self.assertTrue(board.record('session/r1',human,ai,1,replay='r1.html'))
            rows=board.rankings();self.assertEqual([r['kind'] for r in rows],['human','ai'])
            self.assertEqual([r['rating'] for r in rows],[1016.,984.]);self.assertEqual(sum(r['games'] for r in rows),2)
            self.assertTrue(all(r['provisional'] for r in rows))

    def test_duplicate_match_is_idempotent_and_conflicting_result_rolls_back(self):
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            board=LocalLeaderboard(Path(directory)/'board.sqlite');a=board.register('A','human');b=board.register('B','ai',model_id='v1')
            board.record('one',a,b,.5);before=board.rankings()
            self.assertFalse(board.record('one',a,b,.5))
            with self.assertRaisesRegex(ValueError,'conflicting'):board.record('one',a,b,1)
            self.assertEqual(board.rankings(),before)

    def test_unknown_or_partial_result_cannot_enter_the_board(self):
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            board=LocalLeaderboard(Path(directory)/'board.sqlite');a=board.register('A','human');b=board.register('B','ai',model_id='v1')
            for result in (None,'unfinished',float('nan'),True,-1):
                with self.assertRaises(ValueError):board.record('bad',a,b,result)
            self.assertEqual([r['games'] for r in board.rankings()],[0,0])

    def test_ai_versions_keep_separate_results_and_nickname_rename_keeps_rating(self):
        from src.leaderboard import LocalLeaderboard
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'board.sqlite';board=LocalLeaderboard(path)
            a=board.register('Maker','ai',model_id='weights-v1');b=board.register('Maker','ai',model_id='weights-v2');human=board.register('Player','human')
            board.record('one',a,human,1);board.rename(a,'New nickname')
            rows={r['id']:r for r in LocalLeaderboard(path).rankings()}
            self.assertEqual(rows[a]['rating'],1016);self.assertEqual(rows[a]['nickname'],'New nickname');self.assertEqual(rows[b]['rating'],1000)

    def test_a_conflict_in_a_session_rolls_back_prior_rounds_and_metadata(self):
        from src.leaderboard import LocalLeaderboard

        with tempfile.TemporaryDirectory() as directory:
            board = LocalLeaderboard(Path(directory) / 'board.sqlite')
            board.register('Player', participant_id='person')
            board.register('Laika', 'builtin', model_id='game', participant_id='laika')
            board.record('already-awarded', 'person', 'laika', 1)
            before = board.rankings()
            own = dict(nickname='Changed nickname', kind='human', participant_id='person')
            opponent = dict(nickname='Laika', kind='builtin', model_id='game', participant_id='laika')
            with self.assertRaisesRegex(ValueError, 'conflicting'):
                board.record_session(own, opponent, [('fresh-round', .5), ('already-awarded', 0)])
            self.assertEqual(board.rankings(), before)
            self.assertTrue(board.record('fresh-round', 'person', 'laika', .5))


if __name__=='__main__':unittest.main()
