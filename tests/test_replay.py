import unittest
from src.replay import record, verify
from src.arena import Action, MapSpec, Rules

class ReplayTests(unittest.TestCase):
    def test_frozen_actions_replay_identically_and_detect_tampering(self):
        replay = record(MapSpec.open(), Rules(timeout=4), [[Action(),Action()] for _ in range(4)])
        self.assertEqual(verify(replay), None)
        replay['actions'][1][0]['move'] = 1
        self.assertEqual(verify(replay), 2)

    def test_replay_rejects_truncated_actions(self):
        replay = record(MapSpec.open(), Rules(timeout=4), [[Action(),Action()] for _ in range(4)])
        replay['actions'].pop()
        self.assertIsNotNone(verify(replay))
