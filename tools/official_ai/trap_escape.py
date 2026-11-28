"""Opt-in movement trial for a stationary corner contact in official Local."""
import math

from src.arena import Action
from src.strong.model import World, tank_shapes
from .contact_gate import _separation
from .observation import validate_snapshot


STALL_SECONDS = 1.2
PULSE_SECONDS = .3
MAX_FRAME_GAP = .25


class TrapEscape:
    stall_seconds = STALL_SECONDS

    def __init__(self):
        self._reset()

    def _reset(self):
        self.identity = None
        self.last_time = None
        self.anchor = None
        self.since = None
        self.move = 0
        self.until = 0.
        self.started = False

    def step(self, snapshot, action):
        self.started = False
        if (action != Action() or not validate_snapshot(snapshot, allow_special=True)
                or len(snapshot['tanks']) != 2 or snapshot.get('unsupported') != ['trap']
                or snapshot.get('roundEnded') or snapshot.get('projectiles') or snapshot.get('upgrades')):
            self._reset()
            return action
        own, foe = sorted(snapshot['tanks'], key=lambda tank: tank['id'] != snapshot['own_id'])
        now = snapshot.get('now')
        if (not isinstance(now, (int, float)) or not math.isfinite(now)
                or own.get('locked') or foe.get('locked')
                or own.get('weapon') != -1 or foe.get('weapon') != 4):
            self._reset()
            return action

        identity = (snapshot.get('round_id'), own['id'], foe['id'])
        if (identity != self.identity or self.last_time is None
                or not 0 < now - self.last_time <= MAX_FRAME_GAP):
            self._reset()
            self.identity = identity
        self.last_time = now
        if self.move:
            if now + 1e-9 < self.until:
                return Action(self.move)
            self.move = 0
            self.anchor = None

        separation = math.hypot(own['x'] - foe['x'], own['y'] - foe['y'])
        pose = (own['x'], own['y'], foe['x'], foe['y'])
        if not self._in_contact(snapshot, separation):
            self.anchor = None
            return action
        if self.anchor is None or math.dist(self.anchor, pose) > .25:
            self.anchor = pose
            self.since = now
            return action
        if now - self.since + 1e-9 < self.stall_seconds:
            return action

        self.anchor = None
        self.move = self._separating_move(snapshot, separation)
        if self.move:
            self.until = now + PULSE_SECONDS
            self.started = True
        return Action(self.move)

    @staticmethod
    def _in_contact(snapshot, separation):
        return separation <= 4.5

    @staticmethod
    def _separating_move(snapshot, separation):
        # Forecast tank/wall geometry only. Trap position and detonation are
        # absent from this observation and cannot be checked by this model.
        initial = World.from_snapshot(snapshot)
        index = next(i for i, tank in enumerate(initial.tanks) if tank.id == snapshot['own_id'])
        own, foe = initial.tanks[index], initial.tanks[1 - index]
        start, opponent = (own.x, own.y), (foe.x, foe.y)
        best_gain, best_move = .6, 0
        for move in (1, -1):
            world = initial.copy()
            actions = [Action(), Action()]
            actions[index] = Action(move)
            world.step(actions, PULSE_SECONDS)
            result = world.tanks[index]
            end = (result.x, result.y)
            gain = math.dist(end, opponent) - separation
            if (math.dist(end, start) >= 1.0 and gain > best_gain
                    and not world.blocked(result, world.tanks[1 - index])):
                best_gain, best_move = gain, move
        return best_move


class HullTrapEscape(TrapEscape):
    """Try the early geometric exit while the touching hulls can still move."""

    stall_seconds = .3

    @staticmethod
    def _in_contact(snapshot, separation):
        if separation > 6:
            return False
        own, foe = World.from_snapshot(snapshot).tanks
        return any(_separation(a, b) <= .25 for a in tank_shapes(own) for b in tank_shapes(foe))
