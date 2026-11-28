"""Raw topology features and NumPy inference for the learned route network."""
import math

import numpy as np

from src.strong.planner import Navigator


WIDTH, HEIGHT = 8, 6
NODES = WIDTH * HEIGHT
DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
LAYERS = {
    'encode': (16, 8),
    'message': (16, 16),
    'update': (16, 48),
    'cost': (1, 16),
    'score.0': (20, 37),
    'score.2': (1, 20),
    'stop': (1, 16),
}


def graph(walls):
    """Extract observed open doors. No route search is used here."""
    neighbors = np.full((NODES, 4), NODES, dtype=np.int64)
    if not walls:
        return neighbors
    width = int(max(rect[2] for rect in walls) // 10)
    height = int(max(rect[3] for rect in walls) // 10)
    if not 1 <= width <= WIDTH or not 1 <= height <= HEIGHT:
        return neighbors
    for (x, y), connections in Navigator(walls).edges.items():
        for direction, (dx, dy) in enumerate(DIRECTIONS):
            nx, ny = x + dx, y + dy
            if (nx, ny) in connections:
                neighbors[y * WIDTH + x, direction] = ny * WIDTH + nx
    return neighbors


def features(neighbors, goal):
    nodes = np.arange(NODES)
    result = np.zeros((NODES, 8), np.float32)
    result[:, :4] = neighbors < NODES
    result[goal, 4] = 1.
    result[:, 5] = (goal % WIDTH - nodes % WIDTH) / WIDTH
    result[:, 6] = (goal // WIDTH - nodes // WIDTH) / HEIGHT
    result[:, 7] = result[:, :4].any(axis=-1)
    return result


class MazeRouteNetwork:
    def __init__(self, path):
        self.layers = {}
        with np.load(path, allow_pickle=False) as saved:
            for name, (size, inputs) in LAYERS.items():
                weight = saved[name + '.weight']
                bias = saved[name + '.bias']
                if (weight.shape != (size, inputs) or bias.shape != (size,)
                        or weight.dtype != np.float32 or bias.dtype != np.float32
                        or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                    raise ValueError('Invalid learned maze route checkpoint.')
                self.layers[name] = weight, bias

    def _linear(self, name, data):
        weight, bias = self.layers[name]
        return data @ weight.T + bias

    def predict(self, neighbors, goal):
        if neighbors.shape != (NODES, 4) or neighbors.dtype.kind not in 'iu' or np.any((neighbors < 0) | (neighbors > NODES)):
            raise ValueError('Invalid maze graph.')
        if not 0 <= goal < NODES:
            raise ValueError('Goal is outside the learned maze dimensions.')
        base = np.tanh(self._linear('encode', features(neighbors, goal)))
        hidden = base
        open_door = (neighbors < NODES)[..., None]
        for _ in range(16):
            padded = np.concatenate((hidden, np.zeros((1, 16), np.float32)))
            messages = self._linear('message', padded[neighbors])
            aggregate = np.where(open_door, messages, -2.).max(axis=1)
            hidden = np.tanh(self._linear('update', np.concatenate((base, hidden, aggregate), axis=-1)))
        padded = np.concatenate((hidden, np.zeros((1, 16), np.float32)))
        compass = np.broadcast_to(np.eye(4, dtype=np.float32), (NODES, 4, 4))
        adjacent = padded[neighbors]
        current = np.broadcast_to(hidden[:, None, :], adjacent.shape)
        options = np.concatenate((current, adjacent, compass, open_door), axis=-1)
        directions = self._linear('score.2', np.tanh(self._linear('score.0', options))).squeeze(-1)
        return np.concatenate((directions, self._linear('stop', hidden)), axis=-1)


class MazeRouteFeatures:
    """Keep one inference cached for the current map and opponent cell."""
    def __init__(self, network):
        self.network = network
        self.layout_key = None
        self.neighbors = None
        self.goal = None
        self.directions = None

    @staticmethod
    def cell(x, y):
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        xx, yy = math.floor(x / 10), math.floor(y / 10)
        return yy * WIDTH + xx if 0 <= xx < WIDTH and 0 <= yy < HEIGHT else None

    def waypoint(self, walls, own, enemy):
        layout = tuple(tuple(rect) for rect in walls)
        if layout != self.layout_key:
            self.neighbors = graph(layout)
            self.layout_key, self.goal, self.directions = layout, None, None
        origin, goal = self.cell(*own), self.cell(*enemy)
        if (origin is None or goal is None or not (self.neighbors[origin] < NODES).any()
                or not (self.neighbors[goal] < NODES).any()):
            return None
        if goal != self.goal:
            self.directions = self.network.predict(self.neighbors, goal).argmax(axis=-1)
            self.goal = goal
        direction = int(self.directions[origin])
        if direction == 4:
            return None
        node = int(self.neighbors[origin, direction])
        if node == NODES:
            return None
        return 10 * (node % WIDTH) + 5., 10 * (node // WIDTH) + 5.
