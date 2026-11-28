import unittest
from src.arena import Game, MapSpec, Rules
from src.match import play
from src.replay import verify

class MatchTests(unittest.TestCase):
    def test_match_finishes_and_replays_without_bots(self):
        replay=play('open', 9, 'simple', 'simple', Rules(timeout=120))
        self.assertIn(replay['result'], ('p0','p1','draw','timeout'))
        self.assertIsNone(verify(replay))

    def test_bad_bot_name_is_rejected(self):
        with self.assertRaises(ValueError): play('open', 9, 'unknown','simple',Rules(timeout=1))
