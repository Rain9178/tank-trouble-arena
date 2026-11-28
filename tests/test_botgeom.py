import unittest
from src.botgeom import waypoint, line_clear
class GeometryTests(unittest.TestCase):
    def test_line_of_sight_blocked_by_wall(self):
        walls=((90,0,110,140),)
        self.assertFalse(line_clear((50,50),(150,50),walls))
        self.assertTrue(line_clear((50,180),(150,180),walls))
    def test_waypoint_routes_around_wall(self):
        walls=((90,0,110,140),)
        p=waypoint((50,50),(150,50),walls,200,200)
        self.assertIsNotNone(p)
        self.assertLess(p[0],90)
        self.assertGreater(p[1],50)
