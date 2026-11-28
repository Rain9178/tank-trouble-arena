import math, unittest
from src.botgeom import bank_angle
class BankShotTests(unittest.TestCase):
    def test_single_vertical_wall_reflection(self):
        angle=bank_angle((50,50),(50,150),((100,0,110,200),))
        self.assertIsNotNone(angle)
        self.assertAlmostEqual(angle,math.atan2(50,48),places=6)
    def test_wall_cannot_reflect_between_opposite_sides(self):
        self.assertIsNone(bank_angle((50,50),(150,150),((100,0,110,200),)))
