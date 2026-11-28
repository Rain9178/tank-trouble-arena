import unittest
from src.human import action_from_keys
class HumanControlsTests(unittest.TestCase):
    def test_keys_map_to_legal_action_and_cancel_opposites(self):
        a=action_from_keys({'w','a','space'})
        self.assertEqual((a.move,a.turn,a.fire),(1,-1,True))
        a=action_from_keys({'w','s','a','d'})
        self.assertEqual((a.move,a.turn,a.fire),(0,0,False))
