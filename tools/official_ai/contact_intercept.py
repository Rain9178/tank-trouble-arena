"""Experimental flank interception for the original strict contact controller."""
import math

from src.arena import Action
from src.botgeom import line_clear
from src.strong.model import World
from src.strong.planner import error, heading, sign
from .contact_approach import ContactApproachController, ContactApproachPolicy
from .observation import validate_snapshot


class ContactInterceptPolicy(ContactApproachPolicy):
    def decide(self, snapshot):
        original = super().decide(snapshot)
        if (self.last.get('mode') not in ('contact-approach', 'side-offset-contact')
                or not validate_snapshot(snapshot) or len(snapshot['tanks']) != 2
                or snapshot.get('upgrades') or snapshot.get('roundEnded')):
            return original
        world = World.from_snapshot(snapshot)
        own = next(t for t in world.tanks if t.id == snapshot['own_id'])
        foe = next(t for t in world.tanks if t.id != own.id)
        here = own.x, own.y
        distance = math.dist(here, (foe.x, foe.y))
        speed = math.hypot(foe.vx, foe.vy)
        if own.locked or foe.locked or not 5.2 < distance <= 17 or not 2.5 <= speed <= 17.5:
            return original

        # Use current, observed velocity. Both candidate sides are checked
        # against the maze before either can affect the movement score.
        horizon = min(.32, (distance - 4.4) / 16)
        position = foe.x + foe.vx * horizon, foe.y + foe.vy * horizon
        padded = [(a - 2, b - 2, c + 2, d + 2) for a, b, c, d in world.walls]
        if not line_clear((foe.x, foe.y), position, padded):
            return original
        perpendicular = math.cos(foe.angle), math.sin(foe.angle)
        choices = []
        for side in (-1, 1):
            target = (position[0] + side * perpendicular[0] * 4.4,
                      position[1] + side * perpendicular[1] * 4.4)
            if not line_clear(here, target, padded):
                continue
            direction = heading(target[0] - own.x, target[1] - own.y)
            gap = error(direction, own.angle)
            choices.append((math.dist(here, target) + 2. * abs(gap), target, direction, gap))
        if not choices:
            return original
        _, target, direction, gap = min(choices)
        self.last.update(goal=target, mode='intercept-side', interception_seconds=horizon,
                         contact=dict(active=True, reason='lead-moving-side'))
        return self._steer({'angle': own.angle}, direction, Action(int(abs(gap) <= .9), sign(gap)))


class ContactInterceptController(ContactApproachController):
    def __init__(self):
        super().__init__()
        self.strategy = ContactInterceptPolicy()
