"""Run a memory-bounded PPO league with Rust arena physics and NumPy learning."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.neural.external_league import create_external_controller
from src.neural.curriculum import HardStarts,specialist_actions
from src.neural.fast_env import FastArena
from src.neural.forecast_world import accelerated_hybrid_lanes
from src.neural.joint import JointNetwork
from src.neural.league import OpponentPool,training_smoke_ok
from src.neural.league_inputs import RouteObservations,SharedMazeRoute,actor_observations,required_route
from src.neural.maze_profiles import calibrated_layouts
from src.neural.maze_route import MazeRouteNetwork
from src.neural.native_kernel import native_library_path
from src.neural.objectives import decisive_reward,navigation_potential
from tools.evaluate_league_neural import create_controller
from tools.evaluate_neural_sim import actor_action
from tools.official_ai.league import write_journal
from tools.stream_records import file_identity

HYBRID='frozen-hybrid-controller'
EXTERNAL=('killfield-hybrid','killfield-planner')
CONTACT='close-range-specialist'


def wait_for_training_budget(gate, memory, stopped, end, *, pause_seconds):
    """Keep the current PPO state during a brief, memory-only interruption."""
    limit=min(end,time.monotonic()+pause_seconds)
    while not stopped() and time.monotonic()<end:
        if gate():
            if memory():
                return True
        elif gate.evidence.get('observed_matching_workers')!=0:
            return False
        left=limit-time.monotonic()
        if left<=0:
            break
        time.sleep(min(5,left))
    return False


def train(args,allowed,end,resource):
    from src.neural.numpy_ppo import NumpyPPO,generalized_advantage

    rng=np.random.default_rng(args.seed)
    started=time.monotonic()
    initial=JointNetwork(args.initial)
    route_identity=file_identity(args.maze_route)
    route_sha=required_route(initial.metadata,route_identity)
    route=RouteObservations(SharedMazeRoute(MazeRouteNetwork(args.maze_route))) if route_sha else None
    model=NumpyPPO(args.initial,learning_rate=args.learning_rate,anchor_weight=args.anchor)
    profile=json.loads(args.layout_profile.read_text(encoding='utf8'))
    layouts=calibrated_layouts(profile['rows'],args.seed*1009,args.layouts)
    arena=FastArena(args.batch,seed=args.seed,layouts=layouts,max_seconds=40,feature_mode='direct-opponent',
                    trace_hits=True,projectile_mode='observed-v2',kernel='native')
    write_journal(args.out.with_suffix('.layouts.json'),arena.layouts)
    lanes=np.arange(args.batch)
    curriculum=args.curriculum
    pool=OpponentPool(capacity=10 if curriculum!='legacy' else 8,seed=args.seed+1,
                      uniform_fraction=.35 if curriculum!='legacy' else .5,
                      result_window=64 if curriculum!='legacy' else 0,fixed_sampling=curriculum=='fixed')
    for name in ('proxy-pursuer','proxy-evader'):
        pool.add(name,protected=True,identity=dict(kind='proxy',style=name[6:]))
    hybrid=accelerated_hybrid_lanes(args.opponent_hybrid,6,v5_pressure=True)
    _,hybrid_identity=create_controller(f'hybrid-v5:{args.opponent_hybrid}',6,args.maze_route)
    pool.add(HYBRID,protected=True,identity=dict(hybrid_identity,base_forecast='spatial-broad-phase'))
    external={}
    for name in EXTERNAL:
        make,identity=create_external_controller(name,1)
        external[name]=make()
        pool.add(name,protected=True,identity=identity)
    limits={HYBRID:args.hybrid_lanes,'killfield-hybrid':args.killfield_hybrid_lanes,
            'killfield-planner':args.external_lanes}
    minimums=limits if curriculum=='legacy' else dict.fromkeys(limits,1)
    historical={}
    if curriculum!='legacy':
        pool.add(CONTACT,protected=True,identity=dict(kind='capped-contact-rule'))
        pool.add('frozen-initial',protected=True,identity=file_identity(args.initial))
        historical['frozen-initial']=(initial,RouteObservations(route.network) if route else None)
    assigned=np.asarray(pool.assign(args.batch,limits=limits,minimums=minimums),dtype=object)
    hard=HardStarts(.25,args.seed+2) if curriculum=='hard' else None
    history_dir=args.out.with_suffix('')/'history'
    history=[]
    lane_ticks=dict.fromkeys(limits,0)
    initial_id=file_identity(args.initial)
    inputs=dict(initial_sha256=initial_id['sha256'],native_library=file_identity(native_library_path()),
                route_model_sha256=route_sha,maze_profile=file_identity(args.layout_profile),
                trainer=file_identity(__file__),backend=file_identity(ROOT/'src/neural/numpy_ppo.py'))
    status='budget_stopped'
    updates=steps=trained_steps=episodes=wins=losses=draws=censored=0
    last_check=float('-inf')

    def metadata():
        return dict(inputs,stage='numpy-ppo-league',physics_profile='observed-v2',kernel='native',
                    optimizer='numpy-ppo',seed=args.seed,steps=steps,trained_steps=trained_steps,updates=updates,
                    curriculum=curriculum,reward_version='decisive-v2',
                    generated_layouts=args.layouts,learning_rate=args.learning_rate,joint_anchor_weight=args.anchor,
                    threat_model_sha256=initial.metadata.get('threat_model_sha256'),
                    reserved_opponent_lanes=minimums,opponent_lane_caps=limits,environment_version=arena.VERSION)

    def observe():
        raw=actor_observations(arena,0,'direct-opponent',lanes,route)
        return model.prepare(raw)

    def enemies():
        actions=np.zeros(args.batch,dtype=np.int64)
        for name in pool.members:
            group=np.flatnonzero(assigned==name)
            if not len(group):
                continue
            if name in limits:
                lane_ticks[name]+=len(group)
            if name.startswith('proxy-'):
                actions[group]=arena.rule_actions(1,name[6:])[group]
            elif name==CONTACT:
                actions[group]=specialist_actions(arena,1)[group]
            elif name in external:
                living=group[arena.alive[group,1]]
                actions[living]=external[name](arena,1,rng,living) if len(living) else []
            elif name==HYBRID:
                for lane in group[arena.alive[group,1]]:
                    actions[lane]=hybrid.action(lane,lambda:arena.snapshot(int(lane),side=1))
            else:
                actor,enemy_route=historical[name]
                features=actor_observations(arena,1,'direct-opponent',group,enemy_route)
                actions[group]=actor_action(actor,features,rng)
        return actions

    def resources_available():
        nonlocal last_check
        now=time.monotonic()
        if now-last_check>=3:
            last_check=now
            return allowed()
        return True

    while time.monotonic()<end and updates<args.updates:
        prepared=[]
        choices=[]
        old_probs=[]
        value=[]
        rewards=[]
        terminals=[]
        for _ in range(96):
            if time.monotonic()>=end or not resources_available():
                if time.monotonic()<end:
                    status='resource_busy'
                break
            x=observe()
            action,probabilities,estimate=model.sample(x,rng)
            if hard and (steps//args.batch)%8==0:
                hard.observe(arena)
            before=navigation_potential(arena)
            combined=np.column_stack((action,enemies()))
            _,reward,done,info=arena.step(combined,return_observation=False)
            if hard:
                hard.hits(info['hits'])
            after=navigation_potential(arena)
            shaped=decisive_reward(before,after,reward[:,0],done,info['censored'],
                                   arena.time,arena.max_seconds,info['hits'])
            prepared.append(x)
            choices.append(action)
            old_probs.append(probabilities)
            value.append(estimate)
            rewards.append(shaped)
            terminals.append(done)
            steps+=args.batch
            finished=np.flatnonzero(done)
            if len(finished):
                outcomes=info['outcome'][finished]
                cuts=info['censored'][finished]
                pool.record(assigned[finished].tolist(),outcomes.tolist(),cuts.tolist())
                episodes+=len(finished)
                wins+=int(((outcomes>0)&~cuts).sum())
                losses+=int(((outcomes<0)&~cuts).sum())
                draws+=int(((outcomes==0)&~cuts).sum())
                censored+=int(cuts.sum())
                if hard:
                    for lane,outcome,cut in zip(finished,outcomes,cuts,strict=True):
                        hard.settle(lane,assigned[lane],outcome,cut)
                hybrid.reset(finished)
                for controller in external.values():
                    controller.reset(finished)
                arena.reset(finished,return_observation=False)
                assigned[finished]=pool.assign(len(finished),limits=limits,minimums=minimums,active=assigned[~done])
                if hard:
                    for lane in finished:
                        hard.restore(arena,lane,assigned[lane])
        if not prepared or status=='resource_busy' or (curriculum!='legacy' and len(prepared)!=96):
            break
        if not resources_available():
            status='resource_busy'
            break
        _,boot=model.forward(observe())
        advantage,returns=generalized_advantage(np.asarray(rewards),np.asarray(value),np.asarray(terminals),boot)
        advantage=advantage.ravel()
        advantage=(advantage-advantage.mean())/(advantage.std()+1e-6)
        x=np.concatenate(prepared)
        keys=np.concatenate(choices)
        log_probs=np.concatenate(old_probs)
        target=returns.ravel()
        anchor=model.anchor_log_probs(x)
        for _ in range(3):
            for ids in np.array_split(rng.permutation(len(x)),max(1,(len(x)+255)//256)):
                model.update(x[ids],keys[ids],log_probs[ids],advantage[ids],target[ids],
                             anchor_log_probs=anchor[ids] if anchor is not None else None)
            if curriculum=='legacy' and time.monotonic()>=end:
                break
        updates+=1
        trained_steps+=len(x)
        if updates%10==0:
            row=dict(update=updates,steps=steps,episodes=episodes,wins=wins,losses=losses,draws=draws,censored=censored,
                     elapsed=time.monotonic()-started)
            history.append(row)
            print(json.dumps(row),flush=True)
            model.export(args.out,metadata())
        snapshot_period=80 if curriculum=='legacy' else 40
        if curriculum!='fixed' and updates%snapshot_period==0:
            history_dir.mkdir(parents=True,exist_ok=True)
            path=history_dir/f'update-{updates:06d}.npz'
            model.export(path,metadata())
            name=f'history-{updates:06d}'
            if pool.add(name,in_use=set(assigned),identity=file_identity(path)):
                history_route=RouteObservations(route.network) if route else None
                historical[name]=(JointNetwork(path),history_route)
                historical={key:node for key,node in historical.items() if key in pool.members}
                if hard:
                    hard.retain(pool.members)
    if updates>=args.updates:
        status='update_limit'
    model.export(args.out,metadata())
    portable=JointNetwork(args.out)
    smoke=dict(updates=updates,episodes=episodes,settled_episodes=wins+losses+draws,
               pool_stats_match=pool.totals==dict(wins=wins,losses=losses,draws=draws,censored=censored),
               model_loadable=bool(np.isfinite(portable.predict(np.zeros(96,np.float32))).all()),
               hybrid_controller_decisions=hybrid.decisions,
               external_controller_decisions={name:agent.decisions for name,agent in external.items()})
    smoke['passed']=training_smoke_ok(smoke) and hybrid.decisions>0 and all(agent.decisions for agent in external.values())
    result=dict(metadata(),status=status,elapsed=time.monotonic()-started,episodes=episodes,wins=wins,losses=losses,
                draws=draws,censored=censored,model=file_identity(args.out),pool=pool.report(),history=history,
                smoke_evidence=smoke,lane_ticks=lane_ticks,resource_observation=resource(),
                curriculum_replay=hard.report() if hard else None,gradient_updates=model.updates,
                runtime='NumPy actor-critic with Rust wall queries')
    write_journal(args.out.with_suffix('.json'),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('initial','maze-route','layout-profile','opponent-hybrid','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline',required=True)
    parser.add_argument('--stop-file',type=Path)
    parser.add_argument('--seconds',type=int,default=850)
    parser.add_argument('--updates',type=int,default=180)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--hybrid-lanes',type=int,default=2)
    parser.add_argument('--external-lanes',type=int,default=1)
    parser.add_argument('--killfield-hybrid-lanes',type=int)
    parser.add_argument('--layouts',type=int,default=24)
    parser.add_argument('--seed',type=int,default=404971)
    parser.add_argument('--learning-rate',type=float,default=.000065)
    parser.add_argument('--anchor',type=float,default=.25)
    parser.add_argument('--curriculum',choices=('legacy','fixed','league','hard'),default='legacy')
    args=parser.parse_args()
    if args.killfield_hybrid_lanes is None:
        args.killfield_hybrid_lanes=args.external_lanes
    deadline=datetime.fromisoformat(args.deadline)
    if (deadline.utcoffset() is None or not 1<=args.updates<=1200 or not 5<=args.batch<=24
            or min(args.hybrid_lanes,args.external_lanes,args.killfield_hybrid_lanes)<1
            or args.hybrid_lanes+args.external_lanes+args.killfield_hybrid_lanes>=args.batch
            or not 4<=args.layouts<=48 or not 1<=args.seconds<=5400
            or not 0<args.learning_rate<=.001 or not 0<=args.anchor<=2 or args.seed<0):
        parser.error('Invalid bounded NumPy PPO budget.')
    from contextlib import ExitStack
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.artifacts import freeze_sources
    from tools.resource_budget import ResourceBudget,evaluation_memory_floor
    from tools.run_league_campaign import file_range,in_project

    for name in ('initial','maze_route','layout_profile','opponent_hybrid','out'):
        setattr(args,name,in_project(getattr(args,name)))
    if args.out.exists() or args.out.with_suffix('.json').exists() or args.out.with_suffix('').exists():
        raise FileExistsError(args.out)
    left=min(args.seconds,deadline.timestamp()-time.time()-15)
    if left<=0:
        parser.error('No time remains for the training stage.')
    memory=ResourceBudget(evaluation_memory_floor())
    gate=FightingIdle(memory_check=memory)
    def stopped():
        return args.stop_file is not None and args.stop_file.exists()
    end=time.monotonic()+left
    def allowed():
        pause=120 if args.curriculum!='legacy' else 0
        return wait_for_training_budget(gate,memory,stopped,end,pause_seconds=pause)
    if stopped() or not gate() or not memory():
        print(f'NumPy league deferred: {gate.evidence}; current memory: {memory.evidence}',flush=True)
        raise SystemExit(75)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for name in ('official-ai-desktop.lock','neural-training.lock'):
            locks.enter_context(file_range(ROOT/'experiments'/name,create=True))
        freeze_sources(args.out.with_suffix(''),model_paths=[args.initial,args.opponent_hybrid,args.maze_route,
            args.layout_profile,ROOT/'src/neural/native_arena.rs',Path(__file__)])
        result=train(args,allowed,end,lambda:{**gate.evidence,'recent_memory':dict(memory.evidence)})
    print(json.dumps({key:value for key,value in result.items() if key not in ('history','pool')}),flush=True)


if __name__=='__main__':main()
