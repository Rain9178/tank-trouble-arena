import unittest

from src.arena import Action
from src.strong.model import World
from tools.official_ai import evaluate_strong


def corner(now):
    # Geometry of the observed stall, reduced to the two adjacent walls.
    return dict(version='index-YEK2KFUM.js', mode='client local', state='in round',
                own_id='a', round_id='r', now=now, unsupported=['trap'],
                projectiles=[], upgrades=[],
                tanks=[
                    dict(id='a', x=77.7677524, y=15.6130511, angle=6.1236104, weapon=-1),
                    dict(id='b', x=74.1073849, y=15.0993296, angle=-1.7143332, weapon=4),
                ],
                walls=[
                    [(79.6, -.4), (80.4, -.4), (80.4, 40.4), (79.6, 40.4)],
                    [(69.6, 19.6), (79.6, 19.6), (79.6, 20.4), (69.6, 20.4)],
                ])


class TrapEscapeTests(unittest.TestCase):
    def new_escape(self):
        behavior = getattr(evaluate_strong, 'TrapEscape', None)
        self.assertIsNotNone(behavior, 'evaluation has no trap escape policy')
        return behavior()

    def test_recorded_corner_moves_clear_after_a_continuous_stall(self):
        escape = self.new_escape()
        for tick in range(12):
            self.assertEqual(escape.step(corner(tick / 10), Action()), Action())
        snapshot = corner(1.2)
        action = escape.step(snapshot, Action())
        self.assertEqual(action, Action(1))
        world = World.from_snapshot(snapshot)
        world.step([action, Action()], .3)
        self.assertLess(world.tanks[0].y, 12)
        self.assertFalse(world.blocked(world.tanks[0], world.tanks[1]))
        self.assertEqual(escape.step(corner(1.4), Action()), action)
        self.assertEqual(escape.step(corner(1.5), Action()), Action())

    def test_stale_clock_observation_cannot_extend_the_pulse(self):
        escape = self.new_escape()
        for tick in range(13):
            action = escape.step(corner(tick / 10), Action())
        self.assertEqual(action, Action(1))
        self.assertEqual(escape.step(corner(1.2), Action()), Action())

    def test_new_weapon_hazard_round_or_existing_action_interrupts_escape(self):
        for change in ('shell', 'round', 'ended', 'lock', 'opponent_weapon', 'normal', 'existing_action'):
            with self.subTest(change=change):
                escape = self.new_escape()
                for tick in range(13):
                    escape.step(corner(tick / 10), Action())
                snapshot = corner(1.3)
                base = Action()
                if change == 'shell':
                    snapshot['projectiles'] = [dict(x=76, y=15, vx=1, vy=2, radius=.25)]
                if change == 'round':
                    snapshot['round_id'] = 'next'
                if change == 'ended':
                    snapshot['roundEnded'] = True
                if change == 'lock':
                    snapshot['tanks'][0]['locked'] = True
                if change == 'opponent_weapon':
                    snapshot['tanks'][1]['weapon'] = -1
                if change == 'normal':
                    snapshot['unsupported'] = []
                if change == 'existing_action':
                    base = Action(turn=-1)
                self.assertEqual(escape.step(snapshot, base), base)

    def test_hull_escape_can_retreat_before_the_recorded_contact_locks_up(self):
        from tools.official_ai.trap_escape import HullTrapEscape

        state = corner(0.)
        state['tanks'] = [
            dict(id='a', x=53.4735707313459, y=5.035825323931409, angle=4.672924349480572, weapon=-1),
            dict(id='b', x=48.765715396206964, y=5.366969002175081, angle=7.803252233153101, weapon=4,
                 shapes=[[[-1.5, -2], [1.5, -2], [1.5, 2], [-1.5, 2]]]),
        ]
        state['walls'] = [
            [(59.6, .4), (60.4, -.4), (60.4, 19.6), (59.6, 20.4)],
            [(49.6, 9.6), (50.4, 9.6), (50.4, 29.6), (49.6, 30.4)],
            [(59.6, -.4), (59.6, .4), (.4, .4), (.4, -.4)],
        ]
        legacy = self.new_escape()
        hull = HullTrapEscape()
        for tick in range(3):
            state['now'] = tick / 10
            self.assertEqual(hull.step(state, Action()), Action())
            self.assertEqual(legacy.step(state, Action()), Action())
        state['now'] = .3
        self.assertEqual(hull.step(state, Action()), Action(-1))
        self.assertEqual(legacy.step(state, Action()), Action())
        self.assertTrue(hull.started)

        state['tanks'][0]['x'] += 1.
        empty_gap = HullTrapEscape()
        for tick in range(10):
            state['now'] = tick / 10
            self.assertEqual(empty_gap.step(state, Action()), Action())
