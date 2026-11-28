import unittest
from src.arena import Action, Bullet, Game, MapSpec, Rules
from src.tactical import TacticalController

class TacticalTests(unittest.TestCase):
    def test_decision_does_not_change_observed_game(self):
        game = Game(MapSpec.open())
        before = game.digest()
        action = TacticalController().decide(game, 0)
        self.assertIsInstance(action, Action)
        self.assertEqual(game.digest(), before)

    def test_avoids_stationary_wait_under_incoming_bullet(self):
        game = Game(MapSpec.open())
        game.bullets = [Bullet(160,150,-6,0,1,100,age=10)]
        action = TacticalController().decide(game, 0)
        self.assertNotEqual(action.move, 0)
        self.assertFalse(action.fire)

