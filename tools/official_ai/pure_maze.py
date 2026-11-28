"""Direct neural combat policy with a learned maze route observation."""
import numpy as np

from src.arena import Action
from src.botgeom import line_clear
from src.neural.features import MOVES, encode
from src.neural.joint import JOINT_ARCHITECTURES
from src.neural.league_inputs import required_route
from src.neural.maze_route import MazeRouteFeatures, MazeRouteNetwork
from tools.stream_records import file_identity

from .observation import validate_snapshot


def maze_actor_observation(snapshot,route):
    waypoint=None
    if len(snapshot['tanks'])==2 and snapshot['walls']:
        own=next(tank for tank in snapshot['tanks'] if tank['id']==snapshot['own_id'])
        foe=next(tank for tank in snapshot['tanks'] if tank['id']!=own['id'])
        walls=[]
        for polygon in snapshot['walls']:
            xs,ys=zip(*polygon)
            walls.append((min(xs),min(ys),max(xs),max(ys)))
        origin,goal=(own['x'],own['y']),(foe['x'],foe['y'])
        if not line_clear(origin,goal,walls):
            waypoint=route.waypoint(walls,origin,goal)
    return encode(snapshot,waypoint),waypoint


class PureMazePolicy:
    def __init__(self,actor,route_path,*,neural_guard=False,close_shot=False):
        if actor.model.metadata.get('architecture') not in JOINT_ARCHITECTURES:
            raise ValueError('This maze experiment requires a joint-action actor.')
        self.model = actor.model
        self.sha256 = actor.sha256
        identity = file_identity(route_path)
        required_route(self.model.metadata, identity)
        self.route_sha256 = identity['sha256']
        self.route = MazeRouteFeatures(MazeRouteNetwork(route_path))
        if neural_guard and self.model.threat is None:
            raise ValueError('The emergency rule requires an embedded threat predictor.')
        self.neural_guard = neural_guard
        self.close_shot=close_shot
        self.last = {}

    def step(self, reader, snapshot, held=()):
        self.last = dict(variant='pure', pipeline='direct-network', controller_version='pure-maze-v1',
                         physics_shield=False, model_sha256=self.sha256, route_model_sha256=self.route_sha256,
                         feature_mode='learned-maze', turn_seconds=.03)
        if not validate_snapshot(snapshot, allow_special=True):
            self.last.update(suspended=True, reason='unverified current state')
            return Action()

        features,waypoint=maze_actor_observation(snapshot,self.route)
        logits = self.model.predict(features)
        probabilities = np.exp(logits - logits.max())
        index = int(logits.argmax())
        network_index=index
        if getattr(self, 'neural_guard', False):
            from src.neural.threat_guard import choose, confirm_official
            guarded = choose(logits, self.model.threat.predict(features),
                             lambda old, new: confirm_official(reader,snapshot,old,new,held=held))
            index=guarded
        move, turn = MOVES[index % 9]
        action=Action(move,turn,index>=9)
        if getattr(self,'close_shot',False):
            from src.neural.threat_guard import confirm_official_close_shot
            action=confirm_official_close_shot(reader,snapshot,action,held=held)
        if getattr(self,'neural_guard',False) or getattr(self,'close_shot',False):
            network_move,network_turn=MOVES[network_index%9]
            self.last.update(physics_shield=True,proposed_action=network_index,
                             neural_action_retained=action==Action(network_move,network_turn,network_index>=9))
        self.last.update(suspended=False, waypoint=waypoint,
                         fire_probability=float(probabilities[9:].sum() / probabilities.sum()))
        return action
