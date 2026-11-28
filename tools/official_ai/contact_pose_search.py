"""Experimental movement search for acquiring a close side pin."""
import math

from src.arena import Action
from src.botgeom import line_clear
from src.strong.model import World, hit_tank, tank_shapes
from src.strong.planner import error, heading, sign
from .contact_approach import ContactApproachController, ContactApproachPolicy
from .contact_gate import _separation
from .contact_policy import contact_goal
from .observation import validate_snapshot


def pose_cost(own, foe):
    dx, dy = own.x - foe.x, own.y - foe.y
    lateral = abs(dx * math.cos(foe.angle) + dy * math.sin(foe.angle))
    side_approach = max(0.0, 3.3 - lateral)
    aim_error = abs(error(heading(-dx, -dy), own.angle))
    gap = min(_separation(a, b) for a in tank_shapes(own) for b in tank_shapes(foe))
    fx, fy = math.sin(foe.angle), -math.cos(foe.angle)
    exposed = hit_tank(foe.x + fx * 2.5, foe.y + fy * 2.5, fx * 8, fy * 8, own) is not None
    return max(0.0, gap - .12) + 1.5 * side_approach + 2.1 * aim_error + .8 * exposed


class ContactPoseSearchPolicy(ContactApproachPolicy):
    def decide(self, snapshot):
        original = super().decide(snapshot)
        if (self.last.get('mode') not in ('contact-approach', 'side-offset-contact', 'close-side-contact')
                or not validate_snapshot(snapshot) or len(snapshot['tanks']) != 2
                or snapshot.get('upgrades') or snapshot.get('roundEnded')):
            return original
        world = World.from_snapshot(snapshot)
        side = next(i for i, tank in enumerate(world.tanks) if tank.id == snapshot['own_id'])
        own, foe = world.tanks[side], world.tanks[1 - side]
        here, there = (own.x, own.y), (foe.x, foe.y)
        if own.locked or foe.locked or math.dist(here, there) > 7.5 or not line_clear(here, there, world.walls):
            return original
        if snapshot['projectiles'] and contact_goal(snapshot) is None:
            return original

        axial_speed = foe.vx * math.sin(foe.angle) - foe.vy * math.cos(foe.angle)
        enemy = Action(sign(axial_speed, 2.5), sign(foe.angular, .5))
        choices = []
        for move in (0, 1, -1):
            for turn in (0, -1, 1):
                action = Action(move, turn)
                forecast = world.copy()
                ordered = [action, enemy] if side == 0 else [enemy, action]
                straight = [Action(a.move) for a in ordered]
                for _ in range(3):
                    forecast.step(ordered, .03)
                    forecast.step(straight, .02)
                    if forecast.dead:
                        break
                if forecast.dead:
                    continue
                future_own, future_foe = forecast.tanks[side], forecast.tanks[1 - side]
                cost = pose_cost(future_own, future_foe) + .03 * abs(turn)
                choices.append((cost, action != original, action))
        if not choices:
            return original
        _, _, action = min(choices, key=lambda row: row[:2])
        steering = own.angle + .45 * action.turn
        self.last.update(mode='search-side-contact', steering=steering,
                         turn_seconds=.03 if action.turn else 0,
                         contact=dict(active=True, reason='predicted-side-contact'))
        return action


class ContactPoseSearchController(ContactApproachController):
    def __init__(self):
        super().__init__()
        self.strategy = ContactPoseSearchPolicy()

    def provenance(self):
        return dict(super().provenance(), contact_pose_search=True)
