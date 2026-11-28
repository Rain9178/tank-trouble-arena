"""Rank waypoint crossings after a stationary cannon launch."""
import math

from .observation import validate_snapshot
from .reflex import ReflexController


class RecentFireStall:
    def __init__(self):
        self.key = None
        self.anchor = None
        self.started = self.previous = self.fire = None
        self.shell_ids = set()

    def observe(self, snapshot):
        if (not validate_snapshot(snapshot) or len(snapshot['tanks']) != 2
                or snapshot.get('upgrades') or snapshot.get('roundEnded')):
            self.key = None
            return False
        own, foe = sorted(snapshot['tanks'], key=lambda tank: tank['id'] != snapshot['own_id'])
        position = own['x'], own['y']
        timestamp = snapshot.get('now')
        if (foe['id'] == own['id'] or own.get('locked') or foe.get('locked')
                or math.dist(position, (foe['x'], foe['y'])) <= 10
                or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp)
                or not math.hypot(own.get('vx', 0), own.get('vy', 0)) <= .2
                or not abs(own.get('angular', 0)) <= .08):
            self.key = None
            return False
        key = snapshot['round_id'], own['id'], foe['id']
        shells = {p['id']: p.get('age') for p in snapshot['projectiles']
                  if p['owner'] == own['id'] and isinstance(p.get('id'), str)}
        if (self.key != key or not 0 <= timestamp - self.previous <= .25
                or math.dist(position, self.anchor) > .5):
            self.key = key
            self.anchor = position
            self.started = self.previous = timestamp
            self.fire = None
            self.shell_ids = shells.keys()
            return False
        if any(isinstance(shells[i], (int, float)) and 0 <= shells[i] <= .35
               for i in shells.keys() - self.shell_ids):
            self.fire = timestamp
        self.shell_ids = shells.keys()
        self.previous = timestamp
        return timestamp - self.started >= .75 and self.fire is not None and timestamp - self.fire <= 4.


class CrossingForecast:
    def __init__(self, reader, origin, round_id):
        self.reader = reader
        self.origin = origin
        self.round_id = round_id

    def forecast(self, own_id, actions, goal=None, *, own_fire=False, **kwargs):
        result = self.reader.forecast(own_id, actions, goal, own_fire=own_fire, **kwargs)
        if (own_fire or not goal or not result or result.get('test_only')
                or result.get('live_unchanged') is not True or result.get('round_id') != self.round_id):
            return result
        rows = result.get('predictions', [])
        stationary = next((row for row in rows if (row.get('move'), row.get('turn')) == (0, 0)
                           and row.get('dead') is False), None)
        if stationary is None or not isinstance(stationary.get('clearance'), (int, float)):
            return result
        vx, vy = goal[0] - self.origin[0], goal[1] - self.origin[1]
        route_distance = math.hypot(vx, vy)
        if not math.isfinite(route_distance) or route_distance < .55:
            return result
        unit_x, unit_y = vx / route_distance, vy / route_distance
        scored = []
        for row in rows:
            values = [row.get(key) for key in ('x', 'y', 'distance', 'progress', 'clearance')]
            replacement = row
            if (row.get('move') and row.get('dead') is False
                    and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)):
                x, y, distance, progress, clearance = values
                dx, dy = x - self.origin[0], y - self.origin[1]
                along = dx * unit_x + dy * unit_y
                if (clearance >= stationary['clearance'] - .35 and distance >= .8
                        and along >= route_distance and progress < route_distance * .2):
                    offset = abs(dx * unit_y - dy * unit_x) * route_distance / along
                    if offset <= 1.25 and route_distance - offset > progress:
                        replacement = dict(row, progress=route_distance - offset, endpoint_progress=progress)
            scored.append(replacement)
        if any(new is not old for new, old in zip(scored, rows)):
            return dict(result, predictions=scored, waypoint_crossing_scored=True)
        return result


class HybridCrossingController(ReflexController):
    def __init__(self, *, model_path, neural_blend, neural_options):
        super().__init__(variant='neural', model_path=model_path,
                         neural_blend=neural_blend, neural_options=neural_options)
        self.stall = RecentFireStall()

    def step(self, reader, snapshot, held=()):
        if self.stall.observe(snapshot):
            own = next(tank for tank in snapshot['tanks'] if tank['id'] == snapshot['own_id'])
            reader = CrossingForecast(reader, (own['x'], own['y']), snapshot['round_id'])
        return super().step(reader, snapshot, held)

    def provenance(self):
        return dict(super().provenance(), crossing_pressure=True)
