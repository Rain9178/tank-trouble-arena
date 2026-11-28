import unittest
from src.arena import Action
from src.strong.model import World,Tank
from src.strong.inputs import step_with_pulses


class PulseSimulationTests(unittest.TestCase):
    def test_training_matches_28ms_fine_turn_instead_of_full_control_period(self):
        w=World([Tank('a',10,10,0),Tank('b',30,10,0)],[],[])
        step_with_pulses(w,[Action(0,1),Action()],[.028,0],.15)
        self.assertAlmostEqual(w.tanks[0].angle,.14)
        self.assertAlmostEqual(w.now,.15)

if __name__=='__main__':unittest.main()
