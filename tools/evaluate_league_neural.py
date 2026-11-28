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
from src.neural.projectile_physics import PROJECTILE_MODES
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


def profile_scenarios(path,seed,count):
    from src.neural.maze_profiles import calibrated_layouts

    profile=json.loads(Path(path).read_text(encoding='utf8'))
    rng=np.random.default_rng(seed)
    layouts=calibrated_layouts(profile['rows'],seed,count)
    scenarios=[]
    for layout in layouts:
        cols,rows=(round(max(box[axis] for box in layout)/10) for axis in (2,3))
        scenarios.append((int(layout_hash(layout)[:16],16),int(rng.integers(10000,2**31)),cols,rows))
    if len({scenario[0] for scenario in scenarios})!=count:
        raise ValueError('Generated maze geometry is repeated.')
    return scenarios,layouts


def topology_hash(layout):
    from src.strong.planner import Navigator

    geometry=Navigator(layout)
    edges=sorted((cell,sorted(others)) for cell,others in geometry.edges.items())
    return hashlib.sha256(json.dumps(edges,separators=(',',':')).encode()).hexdigest()


def spawn_for(seed,cols,rows):
    rng=np.random.default_rng(seed)
    a,b=rng.choice(cols*rows,size=2,replace=False)
    positions=[[5+10*(node%cols),5+10*(node//cols)] for node in (a,b)]
    return np.asarray(positions,np.float32),rng.uniform(-np.pi,np.pi,2).astype(np.float32)


def starting_arena(scenarios, max_seconds, *, projectile_mode='legacy', kernel='numpy', scenario_layouts=None):
    layouts = scenario_layouts if scenario_layouts is not None else [
        maze_layout(cols, rows, map_seed) for map_seed, _, cols, rows in scenarios]
    backend = {'kernel': kernel} if kernel != 'numpy' else {}
    arena = FastArena(len(scenarios), seed=0, layouts=layouts, max_seconds=max_seconds, trace_hits=True,
                      projectile_mode=projectile_mode, **backend)
    for lane, (_, spawn_seed, cols, rows) in enumerate(scenarios):
        arena.layout_ids[lane] = lane
        arena.walls[lane].fill(1e5)
        arena.walls[lane, :len(layouts[lane])] = layouts[lane]
        arena.positions[lane],arena.angles[lane]=spawn_for(spawn_seed,cols,rows)
    arena.update_goals(force=True)
    return arena


def paired_games(make_actor, make_opponent, scenarios, width, max_seconds, deadline=float('inf'),
                 resource_check=None, replay=None, arena_options=None, scenario_layouts=None,start_at=0):
    games = []
    for offset in range(start_at,len(scenarios),width):
        group = scenarios[offset:offset + width]
        settings=dict(arena_options or {})
        if scenario_layouts is not None:
            settings['scenario_layouts']=scenario_layouts[offset:offset+width]
        for side in (0, 1):
            if time.monotonic() >= deadline or (resource_check and not resource_check()):
                return games
            env = starting_arena(group, max_seconds, **settings)
            controllers = (make_actor(), make_opponent())
            streams = [np.random.default_rng(np.random.SeedSequence([group[0][1], index])) for index in (0, 1)]
            start = [{'positions': pos.tolist(), 'angles': ang.tolist()}
                     for pos, ang in zip(env.positions, env.angles)]
            requests = np.zeros((len(group), 2), dtype=np.int64)
            self_hits = np.zeros((len(group), 2), dtype=np.int64)
            enemy_hits = np.zeros_like(self_hits)
            record = replay is not None and offset==start_at and side==0
            if record:
                replay.update(scenario=group[0], max_seconds=max_seconds, environment=env.VERSION,
                              arena_options=dict(arena_options or {}), actions=[], state_hashes=[], observations=[])
                if scenario_layouts is not None:
                    replay['layout']=settings['scenario_layouts'][0]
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
            if record:
                replay['terminal']=bool(env.done[0])
            for lane, (map_seed, spawn_seed, cols, rows) in enumerate(group):
                advantage = int(env.outcome[lane]) * (1 if side == 0 else -1)
                outcome = 'unfinished' if not env.done[lane] else 'censored' if env.censored[lane] else {
                    1: 'win', -1: 'loss', 0: 'draw'}[advantage]
                elimination=round(float(env.finish[lane])-3,3) if np.isfinite(env.finish[lane]) else None
                games.append(dict(map_seed=map_seed, spawn_seed=spawn_seed, cols=cols, rows=rows,
                                  layout_sha256=layout_hash(env.layouts[lane]), side=side, outcome=outcome,
                                  first_elimination_seconds=elimination,
                                  seconds=round(float(env.time[lane]), 3), start=start[lane],
                                  fire_requests=requests[lane].tolist(), self_hits=self_hits[lane].tolist(),
                                  enemy_hits=enemy_hits[lane].tolist()))
                if getattr(controllers[0],'neural_decisions',None) is not None:
                    games[-1].update(neural_decisions=int(controllers[0].neural_decisions[lane]),
                                     rule_overrides=int(controllers[0].rule_overrides[lane]))
    return games


def terminal_group_prefix(games,scenarios,layouts,width):
    """A resource interruption resumes only after entire groups on both seats."""
    kept=[]
    for offset in range(0,len(scenarios),width):
        group=scenarios[offset:offset+width]
        count=2*len(group)
        segment=games[len(kept):len(kept)+count]
        if len(segment)!=count or any(row['outcome']=='unfinished' for row in segment):
            break
        expected=[]
        for side in (0,1):
            for lane,(map_seed,spawn_seed,cols,rows) in enumerate(group):
                position,angle=spawn_for(spawn_seed,cols,rows)
                start=dict(positions=position.tolist(),angles=angle.tolist())
                expected.append((map_seed,spawn_seed,cols,rows,side,layout_hash(layouts[offset+lane]),start))
        keys=('map_seed','spawn_seed','cols','rows','side','layout_sha256','start')
        if any(tuple(row[key] for key in keys)!=want for row,want in zip(segment,expected)):
            raise ValueError('Saved matchup group does not reproduce its layout and start.')
        if any(row['outcome'] not in ('win','loss','draw','censored') for row in segment):
            raise ValueError('Saved matchup contains an unknown outcome.')
        kept.extend(segment)
    return kept


def verify_league_replay(replay):
    actions = replay['actions']
    hashes = replay['state_hashes']
    if not actions or len(actions) != len(hashes):
        return False
    settings=dict(replay.get('arena_options',{}))
    if 'layout' in replay:
        settings['scenario_layouts']=[replay['layout']]
    env = starting_arena([replay['scenario']], replay['max_seconds'], **settings)
    if replay['environment']!=env.VERSION:
        return False
    for pair, expected in zip(actions, hashes):
        if env.done[0]:
            return False
        env.step([pair], return_observation=False)
        if state_hash(env, 0) != expected:
            return False
    return 'terminal' not in replay or replay['terminal']==bool(env.done[0])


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
    combat_times=[game['first_elimination_seconds'] for game in games
                  if game['outcome']=='win' and game.get('first_elimination_seconds') is not None]
    result=dict(wins=counts['win'], losses=counts['loss'], draws=counts['draw'],
                censored=counts['censored'], unfinished=counts['unfinished'], settled=settled,
                settled_score=(counts['win'] + .5 * counts['draw']) / settled if settled else None,
                exposure_seconds=round(exposure, 3), seconds_to_win_median=median(times) if times else None,
                win_first_elimination_median=median(combat_times) if combat_times else None,
                wins_per_sim_minute=60 * counts['win'] / exposure if exposure else None)
    measured=sum(game.get('neural_decisions',0) for game in games)
    if measured:
        overrides=sum(game.get('rule_overrides',0) for game in games)
        result.update(neural_decisions=measured,rule_overrides=overrides,neural_retained=(measured-overrides)/measured)
    return result


def create_controller(spec, period, route_file, *, external_period=1):
    if spec in ('killfield-hybrid', 'killfield-planner'):
        from src.neural.external_league import create_external_controller
        return create_external_controller(spec, external_period)
    if spec == 'tactical-rule' or spec.startswith(('hybrid:', 'hybrid-v5:')):
        hybrid_checkpoint = spec.split(':', 1)[1] if ':' in spec else None
        v5_pressure = spec.startswith('hybrid-v5:')
        def make():
            if hybrid_checkpoint:
                from src.neural.hybrid_lane import hybrid_lanes
                rule = hybrid_lanes(hybrid_checkpoint, period, v5_pressure=v5_pressure)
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
            result.update(file_identity(hybrid_checkpoint), v5_pressure=v5_pressure)
        return make, result
    if spec in ('proxy-pursuer', 'proxy-evader'):
        return lambda: (lambda env, side, rng, lanes: env.rule_actions(side, spec[6:])[lanes]), {'kind': spec}
    guarded = spec.startswith('guarded:')
    spec = spec.removeprefix('guarded:')
    close_shot=spec.startswith('close-shot:')
    spec=spec.removeprefix('close-shot:')
    actor = load_actor(spec)
    if close_shot:
        from src.neural.joint import JointNetwork
        if not isinstance(actor,JointNetwork):
            raise ValueError('Close-shot assistance requires a joint 18-action actor.')
    if guarded and not getattr(actor,'threat',None):
        raise ValueError('Guarded actors require an embedded threat predictor.')
    route_identity = file_identity(route_file) if route_file else None
    route = required_route(actor.metadata, route_identity)
    network = SharedMazeRoute(MazeRouteNetwork(route_file)) if route else None
    feature_mode = actor.metadata.get('feature_mode', 'navigation')

    def make():
        inputs = RouteObservations(network) if network else None
        if not guarded and not close_shot:
            return lambda env, side, rng, lanes: actor_action(actor, actor_observations(env, side, feature_mode, lanes, inputs), rng)
        from src.neural.threat_guard import choose,confirm_close_shot,confirm_headless

        def act(env, side, rng, lanes):
            if act.neural_decisions is None:
                act.neural_decisions=np.zeros(env.batch,dtype=int)
                act.rule_overrides=np.zeros(env.batch,dtype=int)
            x=actor_observations(env,side,feature_mode,lanes,inputs)
            logits=actor.predict(x)
            risk=actor.threat.predict(x) if guarded else None
            output=logits.argmax(axis=-1)
            act.neural_decisions[lanes]+=1
            for row,lane in enumerate(lanes):
                chosen=int(output[row])
                if guarded:
                    chosen=choose(logits[row],risk[row],lambda old,new:confirm_headless(env,int(lane),side,old,new))
                if close_shot:
                    chosen=confirm_close_shot(env,int(lane),side,chosen)
                act.rule_overrides[lane]+=chosen!=output[row]
                output[row]=chosen
            return output
        act.neural_decisions=None
        act.rule_overrides=None
        return act
    identity=dict(file_identity(spec),feature_mode=feature_mode,
                      action_mode=actor.metadata.get('action_mode', 'sampled'), route_model_sha256=route,
                      neural_guard=guarded)
    if close_shot:
        identity['close_shot']=True
    return make,identity


def evaluate(actor, opponents, seed, pairs, width, seconds, deadline, period, route, gate,
             training_layouts=(), replay_dir=None, *, projectile_mode='legacy', kernel='numpy', external_period=1,
             layout_profile=None,resume_path=None):
    layouts=None
    if layout_profile:
        scenarios,layouts=profile_scenarios(layout_profile,seed,pairs)
    else:
        scenarios=scenarios_for(seed,pairs)
    fingerprint=topology_hash if layout_profile else layout_hash
    train_hashes={fingerprint(layout) for path in training_layouts
                  for layout in json.loads(path.read_text(encoding='utf8'))}
    test_layouts=layouts if layouts is not None else [maze_layout(cols,rows,map_seed) for map_seed,_,cols,rows in scenarios]
    if any(fingerprint(layout) in train_hashes for layout in test_layouts):
        raise ValueError('Evaluation map overlaps a supplied training map.')
    make_actor, identity = create_controller(actor, period, route, external_period=external_period)
    matchups = {}
    example = None
    settings = dict(projectile_mode=projectile_mode,kernel=kernel)
    version = starting_arena(scenarios[:1], seconds, scenario_layouts=layouts[:1] if layouts else None, **settings).VERSION
    profile_identity=file_identity(layout_profile) if layout_profile else None
    resume=None
    if resume_path:
        resume=json.loads(Path(resume_path).read_text(encoding='utf8'))
        fingerprint=dict(actor=identity,intended_pairs=pairs,scenario_seed=seed,max_sim_seconds=seconds,
                         maze_profile=profile_identity,environment=version,kernel=kernel)
        if any(resume.get(key)!=value for key,value in fingerprint.items()) or set(resume['matchups'])!=set(opponents):
            raise ValueError('Cannot resume with a different actor, referee, map profile or opponent list.')
        if resume.get('rules',{}).get('unconstrained_width',width)!=width:
            raise ValueError('Cannot resume with a different pairing width.')
    for opponent in opponents:
        make_enemy, enemy_identity = create_controller(opponent, period, route, external_period=external_period)
        tactical = any(spec == 'tactical-rule' or spec.startswith(('hybrid:', 'hybrid-v5:', 'killfield-'))
                       for spec in (actor, opponent))
        lanes = min(width, 2) if tactical else width
        earlier=[]
        if resume:
            source=resume['matchups'][opponent]
            if source['opponent']!=enemy_identity:
                raise ValueError('Saved opponent identity changed.')
            earlier=terminal_group_prefix(source['games'],scenarios,test_layouts,lanes)
        replay={} if replay_dir and not example and len(earlier)<pairs*2 else None
        games=earlier+paired_games(make_actor,make_enemy,scenarios,lanes,seconds,deadline,gate,
                                   replay=replay,arena_options=settings,scenario_layouts=layouts,start_at=len(earlier)//2)
        if (replay and replay['actions'] and replay['terminal'] and time.monotonic()<deadline
                and (not gate or gate())):
            replay['actor'], replay['opponent'] = identity, enemy_identity
            example = save_league_replay(replay_dir, replay)
        matchups[opponent] = dict(opponent=enemy_identity, games=games, summary=summarize(games),
                                  reused_games=len(earlier),
                                  complete=len(games) == pairs * 2 and all(game['outcome'] != 'unfinished' for game in games))
    actor_path=actor.removeprefix('hybrid:').removeprefix('hybrid-v5:').removeprefix('guarded:').removeprefix('close-shot:')
    return dict(actor=identity, actor_spec=actor_path, matchups=matchups, intended_pairs=pairs, scenario_seed=seed,
                max_sim_seconds=seconds, environment=version, training_map_count=len(train_hashes),
                physics_profile=projectile_mode,kernel=kernel,maze_profile=profile_identity,
                resumed_from=file_identity(resume_path) if resume_path else None,
                rules={'tactical_decision_period': period, 'external_decision_period': external_period,
                       'tactical_parallel_limit': 2,'unconstrained_width':width,
                       'actor_fusion': actor.startswith(('hybrid:', 'hybrid-v5:'))}, example=example,
                scope='Local approximate standard shells. No items, official referee or Laika.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', required=True)
    parser.add_argument('--opponent', required=True, action='append')
    parser.add_argument('--actor-hybrid', action='store_true')
    parser.add_argument('--actor-neural-guard',action='store_true')
    parser.add_argument('--actor-close-shot',action='store_true')
    parser.add_argument('--physics-profile',choices=PROJECTILE_MODES,default='legacy')
    parser.add_argument('--kernel',choices=('numpy','native'),default='numpy')
    parser.add_argument('--maze-route', type=Path)
    parser.add_argument('--training-layouts', type=Path, action='append', default=[])
    parser.add_argument('--layout-profile',type=Path)
    parser.add_argument('--replay-dir', type=Path)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--pairs', type=int, default=12)
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--max-sim-seconds', type=int, default=40)
    parser.add_argument('--rule-period', type=int, default=6)
    parser.add_argument('--external-period', type=int, default=1)
    parser.add_argument('--deadline', required=True)
    parser.add_argument('--stop-file', type=Path)
    args = parser.parse_args()
    wall_deadline = datetime.fromisoformat(args.deadline)
    if wall_deadline.utcoffset() is None:
        parser.error('Use a timezone-aware deadline.')
    left = wall_deadline.timestamp() - time.time() - 10
    if (left <= 0 or not 1 <= args.pairs <= 128 or not 1 <= args.width <= 24
            or not 1 <= args.max_sim_seconds <= 120 or not 1 <= args.rule_period <= 20
            or not 1 <= args.external_period <= 20):
        parser.error('Invalid bounded evaluation budget.')
    if args.actor_hybrid and (args.actor_neural_guard or args.actor_close_shot):
        parser.error('Choose the legacy hybrid or a direct joint actor with rare rule assistance.')
    if args.out.exists() or (args.replay_dir and args.replay_dir.exists()):
        raise FileExistsError(args.out)

    import msvcrt
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.league import write_journal
    from tools.resource_budget import ResourceBudget,evaluation_memory_floor
    gate = FightingIdle(memory_check=ResourceBudget(evaluation_memory_floor()))
    def available():
        return (args.stop_file is None or not args.stop_file.exists()) and gate()
    if not available():
        print(f'Evaluation deferred: {gate.evidence}',flush=True)
        raise SystemExit(75)
    (ROOT / 'experiments').mkdir(exist_ok=True)
    with (ROOT / 'experiments/official-ai-desktop.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        prefix='hybrid:' if args.actor_hybrid else (
            ('guarded:' if args.actor_neural_guard else '')+('close-shot:' if args.actor_close_shot else ''))
        actor=prefix+args.actor
        result = evaluate(actor, args.opponent, args.seed, args.pairs, args.width, args.max_sim_seconds,
                          time.monotonic() + left, args.rule_period, args.maze_route, available, args.training_layouts, args.replay_dir,
                          projectile_mode=args.physics_profile,kernel=args.kernel,external_period=args.external_period,
                          layout_profile=args.layout_profile,resume_path=args.resume_from)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_journal(args.out, result)
    print(json.dumps({name: row['summary'] for name, row in result['matchups'].items()}), flush=True)


if __name__ == '__main__':
    main()
