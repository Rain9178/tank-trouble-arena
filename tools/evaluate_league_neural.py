"""Frozen matchups with reproducible map/spawn pairs and both seat assignments."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.neural.fast_env import FastArena, maze_layout
from src.neural.features import MOVES
from src.neural.league_inputs import RouteObservations, SharedMazeRoute, actor_observations, required_route
from src.neural.loading import load_actor
from src.neural.maze_route import MazeRouteNetwork
from src.neural.rule_lane import RuleLanes
from tools.evaluate_neural_sim import actor_action, state_hash
from tools.stream_records import file_identity


def scenarios_for(seed, count):
    rng = np.random.default_rng(seed)
    sizes = ((6, 4), (7, 5), (5, 4), (8, 6), (5, 3), (6, 5))
    return [(int(map_seed), int(spawn), *sizes[index % len(sizes)])
            for index, (map_seed, spawn) in enumerate(rng.integers(10000, 2**31, size=(count, 2)))]


def layout_hash(layout):
    canonical = sorted([float(v) for v in wall] for wall in layout)
    return hashlib.sha256(json.dumps(canonical, separators=(',', ':')).encode()).hexdigest()


def starting_arena(scenarios, max_seconds):
    layouts = [maze_layout(cols, rows, map_seed) for map_seed, _, cols, rows in scenarios]
    arena = FastArena(len(scenarios), seed=0, layouts=layouts, max_seconds=max_seconds, trace_hits=True)
    for lane, (_, spawn_seed, cols, rows) in enumerate(scenarios):
        rng = np.random.default_rng(spawn_seed)
        a, b = rng.choice(cols * rows, size=2, replace=False)
        arena.layout_ids[lane] = lane
        arena.walls[lane].fill(1e5)
        arena.walls[lane, :len(layouts[lane])] = layouts[lane]
        arena.positions[lane] = [[5 + 10 * (node % cols), 5 + 10 * (node // cols)] for node in (a, b)]
        arena.angles[lane] = rng.uniform(-np.pi, np.pi, 2)
    arena.update_goals(force=True)
    return arena


def paired_games(make_actor, make_opponent, scenarios, width, max_seconds, deadline=float('inf'),
                 resource_check=None, replay=None):
    games = []
    for offset in range(0, len(scenarios), width):
        group = scenarios[offset:offset + width]
        for side in (0, 1):
            if time.monotonic() >= deadline or (resource_check and not resource_check()):
                return games
            env = starting_arena(group, max_seconds)
            controllers = (make_actor(), make_opponent())
            streams = [np.random.default_rng(np.random.SeedSequence([group[0][1], index])) for index in (0, 1)]
            start = [{'positions': pos.tolist(), 'angles': ang.tolist()}
                     for pos, ang in zip(env.positions, env.angles)]
            requests = np.zeros((len(group), 2), dtype=np.int64)
            self_hits = np.zeros((len(group), 2), dtype=np.int64)
            enemy_hits = np.zeros_like(self_hits)
            record = replay is not None and offset == 0 and side == 0
            if record:
                replay.update(scenario=group[0], max_seconds=max_seconds, environment=FastArena.VERSION,
                              actions=[], state_hashes=[], observations=[])
            while not env.done.all():
                if time.monotonic() >= deadline or (resource_check and not resource_check()):
                    break
                actions = np.zeros((len(group), 2), dtype=np.int64)
                for index, physical_side in enumerate((side, 1 - side)):
                    lanes = np.flatnonzero(~env.done & env.alive[:, physical_side])
                    if len(lanes):
                        actions[lanes, physical_side] = controllers[index](env, physical_side, streams[index], lanes)
                    requests[:, index] += actions[:, physical_side] >= 9
                _, _, _, info = env.step(actions, return_observation=False)
                if record and not (replay['observations'] and replay['observations'][-1]['done']):
                    action = int(actions[0, 0])
                    move, turn = MOVES[action % 9]
                    replay['actions'].append(actions[0].tolist())
                    replay['state_hashes'].append(state_hash(env, 0))
                    replay['observations'].append(dict(t=float(env.time[0]), done=bool(env.done[0]),
                                                       snapshot=env.snapshot(),
                                                       action=dict(move=move, turn=turn, fire=action>=9)))
                for hit in info['hits']:
                    index = 0 if hit['shooter'] == side else 1
                    category = self_hits if hit['victim'] == hit['shooter'] else enemy_hits
                    category[hit['arena'], index] += 1
            for lane, (map_seed, spawn_seed, cols, rows) in enumerate(group):
                advantage = int(env.outcome[lane]) * (1 if side == 0 else -1)
                outcome = 'unfinished' if not env.done[lane] else 'censored' if env.censored[lane] else {
                    1: 'win', -1: 'loss', 0: 'draw'}[advantage]
                games.append(dict(map_seed=map_seed, spawn_seed=spawn_seed, cols=cols, rows=rows,
                                  layout_sha256=layout_hash(env.layouts[lane]), side=side, outcome=outcome,
                                  seconds=round(float(env.time[lane]), 3), start=start[lane],
                                  fire_requests=requests[lane].tolist(), self_hits=self_hits[lane].tolist(),
                                  enemy_hits=enemy_hits[lane].tolist()))
    return games


def verify_league_replay(replay):
    actions = replay['actions']
    hashes = replay['state_hashes']
    if replay['environment'] != FastArena.VERSION or not actions or len(actions) != len(hashes):
        return False
    env = starting_arena([replay['scenario']], replay['max_seconds'])
    for pair, expected in zip(actions, hashes):
        if env.done[0]:
            return False
        env.step([pair], return_observation=False)
        if state_hash(env, 0) != expected:
            return False
    return True


def save_league_replay(directory, replay):
    from tools.official_ai.league import write_journal
    from tools.official_ai.replay_export import export

    if not verify_league_replay(replay):
        raise ValueError('The frozen action recording did not reproduce.')
    directory.mkdir(parents=True, exist_ok=False)
    replay = dict(replay)
    observations = replay.pop('observations')
    write_journal(directory / 'episode.json', replay)
    path = directory / 'observations.jsonl'
    with path.open('x', encoding='utf8') as handle:
        for row in observations:
            handle.write(json.dumps(row) + '\n')
    export(path, directory / 'replay.html')
    return {'model_recorded_actions': len(observations), 'reproduced': True}


def summarize(games):
    counts = Counter(game['outcome'] for game in games)
    settled = counts['win'] + counts['loss'] + counts['draw']
    exposure = sum(game['seconds'] for game in games)
    times = [game['seconds'] for game in games if game['outcome'] == 'win']
    return dict(wins=counts['win'], losses=counts['loss'], draws=counts['draw'],
                censored=counts['censored'], unfinished=counts['unfinished'], settled=settled,
                settled_score=(counts['win'] + .5 * counts['draw']) / settled if settled else None,
                exposure_seconds=round(exposure, 3), seconds_to_win_median=median(times) if times else None,
                wins_per_sim_minute=60 * counts['win'] / exposure if exposure else None)


def create_controller(spec, period, route_file):
    if spec == 'tactical-rule' or spec.startswith('hybrid:'):
        hybrid_checkpoint = spec.removeprefix('hybrid:') if spec.startswith('hybrid:') else None
        def make():
            if hybrid_checkpoint:
                from src.neural.hybrid_lane import hybrid_lanes
                rule = hybrid_lanes(hybrid_checkpoint, period)
            else:
                rule = RuleLanes(period)

            def act(env, side, rng, lanes):
                return [rule.action(lane, lambda: env.snapshot(int(lane), side)) for lane in lanes]
            return act
        inputs = ('configs/strong-ai.json', 'src/strong/planner.py', 'tools/official_ai/strong_policy.py')
        if hybrid_checkpoint:
            inputs += ('src/neural/hybrid_lane.py', 'tools/official_ai/neural_policy.py')
        identity = {name: file_identity(ROOT / name)['sha256'] for name in inputs if (ROOT / name).is_file()}
        result = dict(kind='approximate-rule-plus-neural' if hybrid_checkpoint else spec,
                      period_ticks=period, implementation=identity)
        if hybrid_checkpoint:
            result.update(file_identity(hybrid_checkpoint))
        return make, result
    if spec in ('proxy-pursuer', 'proxy-evader'):
        return lambda: (lambda env, side, rng, lanes: env.rule_actions(side, spec[6:])[lanes]), {'kind': spec}
    actor = load_actor(spec)
    route_identity = file_identity(route_file) if route_file else None
    route = required_route(actor.metadata, route_identity)
    network = SharedMazeRoute(MazeRouteNetwork(route_file)) if route else None
    feature_mode = actor.metadata.get('feature_mode', 'navigation')

    def make():
        inputs = RouteObservations(network) if network else None
        return lambda env, side, rng, lanes: actor_action(actor, actor_observations(env, side, feature_mode, lanes, inputs), rng)
    return make, dict(file_identity(spec), feature_mode=feature_mode,
                      action_mode=actor.metadata.get('action_mode', 'sampled'), route_model_sha256=route)


def evaluate(actor, opponents, seed, pairs, width, seconds, deadline, period, route, gate,
             training_layouts=(), replay_dir=None):
    scenarios = scenarios_for(seed, pairs)
    train_hashes = {layout_hash(layout) for path in training_layouts for layout in json.loads(path.read_text(encoding='utf8'))}
    if any(layout_hash(maze_layout(cols, rows, map_seed)) in train_hashes for map_seed, _, cols, rows in scenarios):
        raise ValueError('Evaluation map overlaps a supplied training map.')
    make_actor, identity = create_controller(actor, period, route)
    matchups = {}
    example = None
    for opponent in opponents:
        make_enemy, enemy_identity = create_controller(opponent, period, route)
        tactical = any(spec == 'tactical-rule' or spec.startswith('hybrid:') for spec in (actor, opponent))
        lanes = min(width, 2) if tactical else width
        replay = {} if replay_dir and not matchups else None
        games = paired_games(make_actor, make_enemy, scenarios, lanes, seconds, deadline, gate, replay=replay)
        if replay and replay['actions']:
            replay['actor'], replay['opponent'] = identity, enemy_identity
            example = save_league_replay(replay_dir, replay)
        matchups[opponent] = dict(opponent=enemy_identity, games=games, summary=summarize(games),
                                  complete=len(games) == pairs * 2 and all(game['outcome'] != 'unfinished' for game in games))
    return dict(actor=identity, actor_spec=actor.removeprefix('hybrid:'), matchups=matchups, intended_pairs=pairs, scenario_seed=seed,
                max_sim_seconds=seconds, environment=FastArena.VERSION, training_map_count=len(train_hashes),
                rules={'tactical_decision_period': period, 'tactical_parallel_limit': 2, 'actor_fusion': actor.startswith('hybrid:')}, example=example,
                scope='Local approximate standard shells. No items, official referee or Laika.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', required=True)
    parser.add_argument('--opponent', required=True, action='append')
    parser.add_argument('--actor-hybrid', action='store_true')
    parser.add_argument('--maze-route', type=Path)
    parser.add_argument('--training-layouts', type=Path, action='append', default=[])
    parser.add_argument('--replay-dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--pairs', type=int, default=12)
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--max-sim-seconds', type=int, default=40)
    parser.add_argument('--rule-period', type=int, default=6)
    parser.add_argument('--deadline', required=True)
    parser.add_argument('--stop-file', type=Path)
    args = parser.parse_args()
    wall_deadline = datetime.fromisoformat(args.deadline)
    if wall_deadline.utcoffset() is None:
        parser.error('Use a timezone-aware deadline.')
    left = wall_deadline.timestamp() - time.time() - 10
    if (left <= 0 or not 1 <= args.pairs <= 128 or not 1 <= args.width <= 24
            or not 1 <= args.max_sim_seconds <= 120 or not 1 <= args.rule_period <= 20):
        parser.error('Invalid bounded evaluation budget.')
    if args.out.exists() or (args.replay_dir and args.replay_dir.exists()):
        raise FileExistsError(args.out)

    import msvcrt
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.league import write_journal
    gate = FightingIdle()
    def available():
        return (args.stop_file is None or not args.stop_file.exists()) and gate()
    if not available():
        raise RuntimeError(f'Evaluation deferred: {gate.evidence}')
    (ROOT / 'experiments').mkdir(exist_ok=True)
    with (ROOT / 'experiments/official-ai-desktop.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        actor = 'hybrid:' + args.actor if args.actor_hybrid else args.actor
        result = evaluate(actor, args.opponent, args.seed, args.pairs, args.width, args.max_sim_seconds,
                          time.monotonic() + left, args.rule_period, args.maze_route, available, args.training_layouts, args.replay_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_journal(args.out, result)
    print(json.dumps({name: row['summary'] for name, row in result['matchups'].items()}), flush=True)


if __name__ == '__main__':
    main()
