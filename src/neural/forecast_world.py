"""Opt-in broad phase for isolated tactical forecasts using ``World`` dynamics."""

from functools import lru_cache
import math

from src.strong.model import World
from src.strong.planner import Planner


CELL_METRES = 10.
MAX_INDEX_CELLS = 256
MAX_QUERY_CELLS = 16
MAX_QUERY_CACHE = 256
# World.advance_projectile resolves up to eight bounces and nudges each
# contact by 1e-5 m before continuing the remaining interval.
BOUNCE_MARGIN = .0001


def _cells(x0, y0, x1, y1):
    return tuple(math.floor(value / CELL_METRES) for value in (x0, y0, x1, y1))


class _WallIndex:
    def __init__(self, walls):
        self.walls = walls
        self.buckets = {}
        self.global_walls = 0
        self.all_walls = (1 << len(walls)) - 1
        self.queries = {}
        for index, wall in enumerate(walls):
            a, b, c, d = wall
            if a > c or b > d:
                raise ValueError('wall bounds are reversed')
            x0, y0, x1, y1 = _cells(a, b, c, d)
            bit = 1 << index
            if (x1 - x0 + 1) * (y1 - y0 + 1) > MAX_INDEX_CELLS:
                self.global_walls |= bit
                continue
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    key = x, y
                    self.buckets[key] = self.buckets.get(key, 0) | bit

    def candidates(self, bounds):
        try:
            key = _cells(*bounds)
        except (ValueError, OverflowError):
            return self.walls
        cached = self.queries.get(key)
        if cached is not None:
            return cached
        x0, y0, x1, y1 = key
        if (x1 - x0 + 1) * (y1 - y0 + 1) > MAX_QUERY_CELLS:
            return self.walls
        mask = self.global_walls
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                mask |= self.buckets.get((x, y), 0)
        if mask == self.all_walls:
            return self.walls

        # Least-significant first reproduces source wall order even for a tie.
        selection = []
        while mask:
            bit = mask & -mask
            selection.append(self.walls[bit.bit_length() - 1])
            mask ^= bit
        subset = tuple(selection)
        if len(self.queries) >= MAX_QUERY_CACHE:
            self.queries.clear()
        self.queries[key] = subset
        return subset


@lru_cache(maxsize=64)
def _index(walls):
    return _WallIndex(walls)


@lru_cache(maxsize=64)
def _extent(shapes):
    # Each rotated coordinate stays inside the corresponding local L1 radius.
    extent = 0.
    for polygon in shapes:
        for x, y in polygon:
            radius = abs(x) + abs(y)
            if not math.isfinite(radius):
                return math.inf
            extent = max(extent, radius)
    return extent


def _envelope(x, y, reach_x, reach_y):
    rounding = 32. * math.ulp(max(1., abs(x), abs(y), reach_x, reach_y))
    return x - reach_x - rounding, y - reach_y - rounding, x + reach_x + rounding, y + reach_y + rounding


class ForecastWorld(World):
    """A drop-in isolated forecast that culls distant walls before exact queries.

    Existing planners can pass ``ForecastWorld.from_snapshot`` as their world
    factory. Each forecast copy shares the static wall index. Unindexable
    geometry uses the original world methods.
    """

    def __init__(self, tanks, walls, projectiles, dead=None, round_id='', now=0, *, wall_index=None):
        super().__init__(tanks, walls, projectiles, set() if dead is None else dead, round_id, now)
        self._wall_index = wall_index
        if wall_index is None:
            self._layout()

    def _layout(self):
        try:
            walls = tuple(self.walls)
            if self._wall_index is None or self._wall_index.walls != walls:
                self._wall_index = _index(walls)
        except (TypeError, ValueError, OverflowError):
            self._wall_index = None
        return self._wall_index

    def copy(self):
        clone = super().copy()
        return ForecastWorld(clone.tanks, clone.walls, clone.projectiles, clone.dead,
                             clone.round_id, clone.now, wall_index=self._wall_index)

    def blocked(self, tank, other=None):
        layout = self._layout()
        if layout is None or not math.isfinite(tank.angle):
            return super().blocked(tank, other)
        try:
            extent = _extent(tank.shapes)
        except TypeError:
            return super().blocked(tank, other)
        bounds = _envelope(tank.x, tank.y, extent, extent)
        subset = layout.candidates(bounds)
        if subset is layout.walls:
            return super().blocked(tank, other)
        x0, y0, x1, y1 = bounds
        if not any(a <= x1 and b <= y1 and c >= x0 and d >= y0 for a, b, c, d in subset):
            if other is None or math.hypot(tank.x-other.x, tank.y-other.y) > 6.:
                return False
            subset = ()
        return World(self.tanks, subset, self.projectiles).blocked(tank, other)

    def advance_projectile(self, shell, dt):
        layout = self._layout()
        if layout is None or dt < 0. or shell.radius < 0.:
            return super().advance_projectile(shell, dt)
        # Axis reflections do not increase component speed. Include the full
        # possible travel in both directions, not merely the first segment.
        margin = shell.radius + BOUNCE_MARGIN
        bounds = _envelope(shell.x, shell.y, abs(shell.vx) * dt + margin, abs(shell.vy) * dt + margin)
        subset = layout.candidates(bounds)
        if subset is layout.walls:
            return super().advance_projectile(shell, dt)
        resolver = World(self.tanks, subset, self.projectiles, dead=self.dead)
        return resolver.advance_projectile(shell, dt)


def _forecast_view(world):
    if isinstance(world, ForecastWorld):
        return world
    # Planner forecasts copy their input before advancing dynamics.
    return ForecastWorld(world.tanks, world.walls, world.projectiles, world.dead, world.round_id, world.now)


class ForecastPlanner(Planner):
    """Use the broad phase behind the existing planner's policy entry points."""

    def decide(self, observed, side, allow_fire=True):
        return super().decide(_forecast_view(observed), side, allow_fire=allow_fire)

    def survive(self, observed, side):
        return super().survive(_forecast_view(observed), side)


def accelerated_hybrid_lanes(checkpoint,period,*,v5_pressure=False):
    """Accelerate the base tactical search while keeping the advisor path frozen."""
    from src.neural.hybrid_lane import HybridPolicy
    from src.neural.rule_lane import RuleLanes

    def make():
        policy=HybridPolicy(checkpoint,v5_pressure=v5_pressure)
        planner=policy.rules.planner
        policy.rules.planner=ForecastPlanner(planner.weights,planner.horizon)
        return policy

    return RuleLanes(period,factory=make)

    def shot_trial(self, observed, side, selected, goal, aim, kind):
        world = _forecast_view(observed)
        return super().shot_trial(world, side, selected, goal, aim, kind)
