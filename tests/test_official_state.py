import unittest
from tools.official_ai.observation import validate_snapshot


class OfficialStateTests(unittest.TestCase):
    def sample(self):
        return dict(version='index-YEK2KFUM.js', mode='client local', state='in round',
                    own_id='guest', tanks=[dict(id='guest', x=5, y=5, angle=0, weapon=-1),
                                          dict(id='Laika', x=15, y=5, angle=0, weapon=-1)],
                    walls=[], projectiles=[], round_id='r1', unsupported=[])

    def test_local_only(self):
        sample = self.sample()
        self.assertTrue(validate_snapshot(sample))
        sample['mode'] = 'client online'
        self.assertFalse(validate_snapshot(sample))

    def test_version_and_dead_player_fail_closed(self):
        sample = self.sample(); sample['version'] = 'future.js'
        self.assertFalse(validate_snapshot(sample))
        sample = self.sample(); sample['tanks'].pop(0)
        self.assertFalse(validate_snapshot(sample))

    def test_nonfinite_position_rejected(self):
        sample = self.sample(); sample['tanks'][0]['x'] = float('nan')
        self.assertFalse(validate_snapshot(sample))

    def test_powerup_marked_unsupported(self):
        sample = self.sample(); sample['tanks'][0]['weapon'] = 3
        self.assertFalse(validate_snapshot(sample))

    def test_special_mode_still_rejects_online_state(self):
        s=self.sample();s['tanks'][1]['weapon']=6
        self.assertTrue(validate_snapshot(s,allow_special=True))
        s['mode']='client online'
        self.assertFalse(validate_snapshot(s,allow_special=True))


if __name__ == '__main__': unittest.main()
