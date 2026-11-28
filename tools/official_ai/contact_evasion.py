"""Experimental shell avoidance while taking up a side pin."""
import math

from src.arena import Action
from src.strong.model import World, hit_tank, segment_box
from src.strong.planner import sign
from .contact_pose_search import ContactPoseSearchPolicy
from .observation import validate_snapshot


def imminent_direct_shot(world, own, foe):
    distance = math.hypot(foe.x - own.x, foe.y - own.y)
    if distance > 16.5 or any(p.owner == foe.id and p.age < .22 for p in world.projectiles):
        return False
    ux, uy = math.sin(foe.angle), -math.cos(foe.angle)
    x, y = foe.x + ux * 2.5, foe.y + uy * 2.5
    dx, dy = ux * 14, uy * 14
    strike = hit_tank(x, y, dx, dy, own)
    if strike is None:
        return False
    for a, b, c, d in world.walls:
        collision = segment_box(x, y, dx, dy, (a - .25, b - .25, c + .25, d + .25))
        if collision is not None and collision[0] <= strike:
            return False
    return True


def trial(world, side, action, opponent, threat):
    copy = world.copy()
    own = copy.tanks[side]
    if threat:
        copy.shoot(1 - side)
    margin = 12.
    straight = [Action(action.move), Action(opponent.move)]
    if side == 1:
        straight.reverse()
    for tick in range(10):
        steering = Action(action.move, action.turn if tick < 4 else 0)
        pair = [steering, opponent] if side == 0 else [opponent, steering]
        copy.step(pair, .03)
        copy.step(straight, .02)
        if own.id in copy.dead:
            return None
        for shell in copy.projectiles:
            if shell.owner != own.id or shell.deadly:
                margin = min(margin, math.hypot(shell.x - own.x, shell.y - own.y))
    return (own.x, own.y), margin


class ContactEvasionPolicy(ContactPoseSearchPolicy):
    def decide(self, snapshot):
        original = super().decide(snapshot)
        if (self.last.get('mode') == 'hold-side-pin' or not validate_snapshot(snapshot)
                or len(snapshot['tanks']) != 2 or snapshot.get('upgrades') or snapshot.get('roundEnded')):
            return original
        world = World.from_snapshot(snapshot)
        side = next(i for i, tank in enumerate(world.tanks) if tank.id == snapshot['own_id'])
        own, foe = world.tanks[side], world.tanks[1 - side]
        if own.locked or foe.locked:
            return original
        threat = imminent_direct_shot(world, own, foe)
        near_shell = any(math.hypot(p.x - own.x, p.y - own.y) <= 14.5 for p in world.projectiles)
        if not threat and not near_shell:
            return original
        axial_speed = foe.vx * math.sin(foe.angle) - foe.vy * math.cos(foe.angle)
        opponent = Action(sign(axial_speed, 2.5), sign(foe.angular, .5))
        if trial(world, side, original, opponent, threat) is not None:
            return original
        goal = self.last.get('goal', (foe.x, foe.y))
        choices = []
        for move in (0, 1, -1):
            for turn in (0, -1, 1):
                action = Action(move, turn)
                if action == original:
                    continue
                tested = trial(world, side, action, opponent, threat)
                if tested is not None:
                    destination, margin = tested
                    cost = math.dist(destination, goal) - .8 * min(margin, 6.) + .05 * abs(turn)
                    choices.append((cost, action, destination))
        if not choices:
            return original
        _, chosen, destination = min(choices, key=lambda row: row[0])
        self.last.update(mode='evade-before-contact', goal=destination, steering=own.angle + .6 * chosen.turn,
                         turn_seconds=.03 if chosen.turn else 0,
                         contact=dict(active=False, reason='predicted-incoming-shell'))
        return chosen
