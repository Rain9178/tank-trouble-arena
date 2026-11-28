"""Experimental waypoint and flank approach with the original contact fire gate."""
import math

from src.arena import Action
from src.botgeom import line_clear
from src.strong.model import World
from src.strong.planner import error, heading, sign
from .contact_policy import ContactPolicy
from .observation import validate_snapshot
from .reflex import ReflexController


class ContactApproachPolicy(ContactPolicy):
    def decide(self, snapshot):
        original = super().decide(snapshot)
        mode = self.last.get('mode')
        if (mode not in ('contact-approach', 'side-offset-contact')
                or not validate_snapshot(snapshot) or len(snapshot['tanks']) != 2
                or snapshot.get('roundEnded') or snapshot.get('upgrades')):
            return original

        own = next(tank for tank in snapshot['tanks'] if tank['id'] == snapshot['own_id'])
        foe = next(tank for tank in snapshot['tanks'] if tank['id'] != own['id'])
        if own.get('locked') or foe.get('locked'):
            return original
        position = own['x'], own['y']
        goal = self.last['goal']
        distance = math.dist(position, goal)
        aim = self.last['aim']

        if mode == 'side-offset-contact' and distance <= 1.25:
            dx, dy = own['x'] - foe['x'], own['y'] - foe['y']
            lateral = dx * math.cos(foe['angle']) + dy * math.sin(foe['angle'])
            opponent = foe['x'], foe['y']
            if abs(lateral) >= 2 and line_clear(position, opponent, World.from_snapshot(snapshot).walls):
                gap = error(aim, own['angle'])
                self.last.update(goal=opponent, mode='close-side-contact')
                return self._steer(own, aim, Action(int(abs(gap) <= .12), sign(gap)))

        # Centering a tank in a maze cell is separate from aiming at the enemy.
        if not .45 < distance <= 3:
            return original
        direction = heading(goal[0] - own['x'], goal[1] - own['y'])
        gap = error(direction, own['angle'])
        move = 1
        if abs(gap) > math.pi / 2:
            direction += math.pi
            gap = error(direction, own['angle'])
            move = -1
        return self._steer(own, direction, Action(move if abs(gap) <= .65 else 0, sign(gap)))

    def _steer(self, own, steering, action):
        self.last.update(steering=steering, turn_seconds=min(.12, abs(error(steering, own['angle'])) / 5) if action.turn else 0)
        return action


class WaypointForecast:
    def __init__(self, reader, own, round_id):
        self.reader = reader
        self.own = own
        self.round_id = round_id

    def read(self):
        read = getattr(self.reader, 'read', None)
        return read() if read else None

    def forecast(self, own_id, actions, goal=None, *, horizon=.35, own_fire=False, **kwargs):
        long = self.reader.forecast(own_id, actions, goal, horizon=horizon, own_fire=own_fire, **kwargs)
        if (own_fire or horizon <= .12 or not goal or not self._verified(long)
                or not .45 < math.dist(self.own, goal) <= 3):
            return long
        short = self.reader.forecast(own_id, actions, goal, horizon=.12, own_fire=False, **kwargs)
        if not self._verified(short):
            return long
        progress = {(r['move'], r['turn']): r.get('progress') for r in short['predictions']}
        keys = [(r['move'], r['turn']) for r in long['predictions']]
        if (len(progress) != len(short['predictions']) or set(keys) != set(progress)
                or any(type(p) not in (int, float) or not math.isfinite(p) for p in progress.values())):
            return long
        return dict(long, waypoint_progress_horizon=.12,
                    predictions=[dict(r, progress=progress[key]) for r, key in zip(long['predictions'], keys)])

    def _verified(self, result):
        return (result and result.get('live_unchanged') is True and not result.get('test_only')
                and result.get('round_id') == self.round_id and result.get('predictions'))


class ContactApproachController(ReflexController):
    def __init__(self):
        super().__init__(strategy=ContactApproachPolicy(), variant='contact')

    def step(self, reader, snapshot, held=()):
        return super().step(self._reader_for(reader, snapshot), snapshot, held)

    @staticmethod
    def _reader_for(reader, snapshot):
        if validate_snapshot(snapshot) and len(snapshot['tanks']) == 2 and not snapshot.get('roundEnded'):
            own = next(tank for tank in snapshot['tanks'] if tank['id'] == snapshot['own_id'])
            return WaypointForecast(reader, (own['x'], own['y']), snapshot['round_id'])
        return reader

    def provenance(self):
        return dict(super().provenance(), contact_approach=True)
