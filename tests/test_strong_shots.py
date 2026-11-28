import math
import unittest
from src.strong.model import World,Tank
from src.strong.shots import trace_shot


class ShotSearchTests(unittest.TestCase):
    def test_two_bounce_path_reaches_target_without_crossing_owner(self):
        w=World([Tank('a',5,5,0),Tank('b',5,15,0)],
                [(-.4,-.4,20.4,.4),(-.4,19.6,20.4,20.4),(-.4,-.4,.4,20.4),(19.6,-.4,20.4,20.4)],[])
        result=trace_shot(w,0,math.atan2(28.7,-18.7))
        self.assertEqual(result['hit'],'b')
        self.assertGreaterEqual(result['bounces'],2)

if __name__=='__main__':unittest.main()
