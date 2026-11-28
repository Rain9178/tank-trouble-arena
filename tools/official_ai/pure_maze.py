"""Direct neural combat policy with a learned maze route observation."""
import numpy as np

from src.arena import Action
from src.botgeom import line_clear
from src.neural.features import MOVES, encode
from src.neural.joint import ARCHITECTURE
from src.neural.league_inputs import required_route
from src.neural.maze_route import MazeRouteFeatures, MazeRouteNetwork
from tools.stream_records import file_identity

from .observation import validate_snapshot


class PureMazePolicy:
    def __init__(self, actor, route_path):
        if actor.model.metadata.get('architecture') != ARCHITECTURE:
            raise ValueError('This maze experiment requires a joint-action actor.')
        self.model = actor.model
        self.sha256 = actor.sha256
        identity = file_identity(route_path)
        required_route(self.model.metadata, identity)
        self.route_sha256 = identity['sha256']
        self.route = MazeRouteFeatures(MazeRouteNetwork(route_path))
        self.last = {}

    def step(self, reader, snapshot, held=()):
        self.last = dict(variant='pure', pipeline='direct-network', controller_version='pure-maze-v1',
                         physics_shield=False, model_sha256=self.sha256, route_model_sha256=self.route_sha256,
                         feature_mode='learned-maze', turn_seconds=.03)
        if not validate_snapshot(snapshot, allow_special=True):
            self.last.update(suspended=True, reason='unverified current state')
            return Action()

        waypoint = None
        if len(snapshot['tanks']) == 2 and snapshot['walls']:
            own = next(tank for tank in snapshot['tanks'] if tank['id'] == snapshot['own_id'])
            foe = next(tank for tank in snapshot['tanks'] if tank['id'] != own['id'])
            walls = []
            for polygon in snapshot['walls']:
                xs, ys = zip(*polygon)
                walls.append((min(xs), min(ys), max(xs), max(ys)))
            origin, goal = (own['x'], own['y']), (foe['x'], foe['y'])
            if not line_clear(origin, goal, walls):
                waypoint = self.route.waypoint(walls, origin, goal)

        logits = self.model.predict(encode(snapshot, waypoint))
        probabilities = np.exp(logits - logits.max())
        index = int(logits.argmax())
        move, turn = MOVES[index % 9]
        self.last.update(suspended=False, waypoint=waypoint,
                         fire_probability=float(probabilities[9:].sum() / probabilities.sum()))
        return Action(move, turn, index >= 9)
