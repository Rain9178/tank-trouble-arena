"""Observations required by portable actors in the headless arena."""
from functools import lru_cache

import numpy as np

from .maze_route import MazeRouteFeatures


def required_route(metadata, supplied):
    expected = metadata.get('route_model_sha256')
    if expected and (not supplied or supplied['sha256'] != expected):
        raise ValueError('The actor requires its matching learned maze route checkpoint.')
    return expected


class SharedMazeRoute:
    def __init__(self, network, capacity=512):
        self.network = network
        self.lookup = lru_cache(maxsize=capacity)(self._predict)

    def _predict(self, matrix, shape, goal):
        neighbors = np.frombuffer(matrix, dtype=np.int64).reshape(shape)
        return self.network.predict(neighbors, goal)

    def predict(self, neighbors, goal):
        matrix = np.ascontiguousarray(neighbors, dtype=np.int64)
        return self.lookup(matrix.tobytes(), matrix.shape, goal)


class RouteObservations:
    def __init__(self, network):
        self.network = network
        self.features = {}

    def apply(self, arena, side, observations, lanes):
        own = arena.positions[lanes, side]
        foe = arena.positions[lanes, 1 - side]
        walls = arena.walls[lanes]
        hit, _ = arena._entry(own[:, None], (foe - own)[:, None], walls[..., :2], walls[..., 2:])
        blocked = np.isfinite(hit).any(axis=-1) & arena.alive[lanes].all(axis=-1)
        for row in np.flatnonzero(blocked):
            lane = lanes[row]
            layout = arena.layouts[arena.layout_ids[lane]]
            if (side, lane) not in self.features:
                self.features[side, lane] = MazeRouteFeatures(self.network)
            waypoint = self.features[side, lane].waypoint(layout, own[row], foe[row])
            if waypoint is None:
                continue
            dx, dy = waypoint - own[row]
            angle = arena.angles[lane, side]
            sine, cosine = np.sin(angle), np.cos(angle)
            bearing = np.arctan2(dx, -dy) - angle
            observations[row, 92:] = ((cosine * dx + sine * dy) / 40, (sine * dx - cosine * dy) / 40,
                                      np.sin(bearing), np.cos(bearing))
        return observations


def actor_observations(arena, side, feature_mode, lanes, route=None, *, base=None):
    observations = (arena.observe(side, feature_mode=feature_mode) if base is None else base)[lanes]
    return route.apply(arena, side, observations, lanes) if route else observations
