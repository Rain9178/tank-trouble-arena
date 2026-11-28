"""Finite CPU PPO with a bounded adaptive opponent pool; not official Laika."""
from pathlib import Path
import argparse
import copy
from datetime import datetime
import json
import math
import os
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from src.neural.fast_env import FastArena,maze_layout
from src.neural.league_inputs import RouteObservations,SharedMazeRoute,actor_observations,required_route
from src.neural.loading import load_actor
from src.neural.league import ExpertExamples,OpponentPool,training_smoke_ok
from src.neural.maze_route import MazeRouteNetwork
from src.neural.objectives import active_reward,decisive_reward,navigation_potential
from src.neural.rule_lane import RuleLanes
from tools.evaluate_neural_sim import actor_action
from tools.stream_records import file_identity


def train(initial,out,data,opponent_paths=(),seconds=1200,batch=64,seed=271,deadline=None,resource_check=None,
          *, rule_lanes=0,rule_period=5,maze_route=None,generated_layouts=0,max_updates=None,
          learning_rate=.00015,joint_anchor_weight=.08,history_interval=40,reward_version='active-v1',
          rule_imitation_weight=0.,hybrid_opponent=None,hybrid_lanes=0):
    import torch
    import torch.nn.functional as F
    from src.neural.ppo_actor import LeagueActor
    from tools.official_ai.league import write_journal
    from tools.train_neural import generalized_advantage,training_layouts,budget

    torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    started=time.monotonic();end=budget(seconds,deadline);out=Path(out)
    model=LeagueActor(initial)
    actor_mode=model.metadata.get('feature_mode','navigation')
    action_mode='joint-greedy' if model.joint else 'sampled'
    if actor_mode not in ('navigation','direct-opponent'):raise ValueError('unsupported actor feature mode')
    route_identity=file_identity(maze_route) if maze_route else None
    route_sha=required_route(model.metadata,route_identity)
    route_network=SharedMazeRoute(MazeRouteNetwork(maze_route)) if route_identity else None
    own_route=RouteObservations(route_network) if route_sha else None
    with np.load(data,allow_pickle=False) as arrays:
        if str(arrays.get('feature_mode','navigation'))!=actor_mode:raise ValueError('dataset and actor feature modes differ')
        ids=np.flatnonzero(arrays['split']==0)
        if not len(ids):raise ValueError('no training rows')
        anchor_x=torch.from_numpy(arrays['x'][ids].copy());anchor_y=torch.from_numpy(arrays['move'][ids].copy()).long()
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    reference=copy.deepcopy(model).eval() if model.joint and joint_anchor_weight else None
    layouts=training_layouts(data)
    sizes=((6,4),(7,5),(5,4),(8,6),(6,5))
    layouts.extend(maze_layout(*sizes[index%len(sizes)],seed=seed*1009+index) for index in range(generated_layouts))
    if reward_version not in ('active-v1','decisive-v2'):raise ValueError('unknown league reward')
    decisive=reward_version=='decisive-v2'
    env=FastArena(batch,seed=seed,layouts=layouts,max_seconds=40,feature_mode=actor_mode,trace_hits=decisive)
    write_journal(out.with_suffix('.layouts.json'),env.layouts)
    all_lanes=np.arange(batch)
    pool=OpponentPool(capacity=8,seed=seed+1);frozen={}
    for style in ('pursuer','evader'):pool.add('proxy-'+style,protected=True,identity={'kind':'proxy','style':style})
    if not 0<=rule_lanes<=batch:raise ValueError('invalid tactical rule lane count')
    rules=RuleLanes(rule_period) if rule_lanes else None
    if rule_imitation_weight and not rules:raise ValueError('rule imitation requires tactical lanes')
    expert=ExpertExamples() if rule_imitation_weight else None
    rule_name='tactical-rule'
    hybrid_name='frozen-hybrid-controller'
    hybrid=None
    limits={}
    if rules:
        limits[rule_name]=rule_lanes
        pool.add(rule_name,protected=True,identity={'kind':'project-tactical-rule','decision_period_ticks':rule_period,
                                                   'lane_cap':rule_lanes})
    if hybrid_opponent:
        from src.neural.hybrid_lane import hybrid_lanes as make_hybrid
        if not 1<=hybrid_lanes<=batch:raise ValueError('invalid hybrid lane count')
        hybrid=make_hybrid(hybrid_opponent,rule_period)
        limits[hybrid_name]=hybrid_lanes
        pool.add(hybrid_name,protected=True,identity=dict(file_identity(hybrid_opponent),
                 kind='project-approximate-rule-plus-neural',decision_period_ticks=rule_period,lane_cap=hybrid_lanes))
    if len(opponent_paths)>5-bool(rules)-bool(hybrid):raise ValueError('too many frozen models; reserve a history slot')
    opponent_hashes=set()
    for index,path in enumerate(opponent_paths):
        identity=file_identity(path);opponent=load_actor(path);opponent_meta=opponent.metadata;mode=opponent_meta.get('feature_mode','navigation');enemy_action_mode=opponent_meta.get('action_mode','sampled')
        if identity['sha256'] in opponent_hashes:continue
        opponent_hashes.add(identity['sha256'])
        if mode not in ('navigation','direct-opponent'):raise ValueError('unsupported opponent feature mode')
        if enemy_action_mode not in ('sampled','greedy','joint-greedy'):raise ValueError('unsupported frozen opponent action mode')
        enemy_route_sha=required_route(opponent_meta,route_identity)
        name=f'frozen-{index}-{identity["sha256"][:12]}'
        pool.add(name,protected=True,identity=dict(identity,feature_mode=mode,action_mode=enemy_action_mode,route_model_sha256=enemy_route_sha))
        frozen[name]=(opponent,mode,RouteObservations(route_network) if enemy_route_sha else None)
    assigned=np.asarray(pool.assign(batch,limits=limits),dtype=object)
    steps=episodes=wins=losses=draws=censored=update=0;status='budget_stopped';last_check=-100;history=[]
    initial_identity=file_identity(initial);dataset_identity=file_identity(data)
    def metadata(stage='ppo-adaptive-league'):
        return dict(stage=stage,seed=seed,steps=steps,updates=update,learning_rate=learning_rate,feature_mode=actor_mode,action_mode=action_mode,reward_version=reward_version,
                    environment_version=env.VERSION,trigger_mode=env.trigger_mode,initial_sha256=initial_identity['sha256'],dataset_sha256=dataset_identity['sha256'],
                    route_model_sha256=route_sha,generated_layouts=generated_layouts,joint_anchor_weight=joint_anchor_weight if model.joint else 0.,
                    rule_imitation_weight=rule_imitation_weight,
                    opponent_selection='half-uniform half-squared-loss-rate; per-episode; beta(1,1) prior')
    def own_observations(lanes=all_lanes):
        return torch.from_numpy(actor_observations(env,0,actor_mode,lanes,own_route))
    def enemy_actions():
        result=np.zeros(batch,dtype=np.int64)
        observation_cache={}
        demonstrations=[]
        for name in pool.members:
            lanes=np.flatnonzero(assigned==name)
            if not len(lanes):continue
            if name.startswith('proxy-'):result[lanes]=env.rule_actions(1,name[6:])[lanes]
            elif name==hybrid_name:
                for lane in lanes:
                    if env.alive[lane,1]:result[lane]=hybrid.action(lane,lambda:env.snapshot(int(lane),side=1))
            elif name==rule_name:
                for lane in lanes:
                    if env.alive[lane,1]:
                        before=rules.decisions
                        result[lane]=rules.action(lane,lambda:env.snapshot(int(lane),side=1))
                        if expert is not None and rules.decisions!=before and env.alive[lane,0]:
                            demonstrations.append(lane)
            else:
                net,mode,route=frozen[name]
                if mode not in observation_cache:observation_cache[mode]=env.observe(1,feature_mode=mode)
                result[lanes]=actor_action(net,actor_observations(env,1,mode,lanes,route,base=observation_cache[mode]),rng)
        if demonstrations:
            examples=actor_observations(env,1,actor_mode,demonstrations,own_route,base=observation_cache.get(actor_mode))
            for lane,observation in zip(demonstrations,examples):
                expert.capture(lane,observation,result[lane])
        return result
    while time.monotonic()<end:
        if max_updates is not None and update>=max_updates:
            status='update_limit';break
        if resource_check and time.monotonic()-last_check>10:
            last_check=time.monotonic()
            if not resource_check():status='resource_busy';break
        model.eval();observations=[];actions=[];log_probs=[];rewards=[];values=[];terminals=[]
        for tick in range(128):
            obs=own_observations()
            with torch.no_grad():
                logits,value=model(obs);policy=torch.distributions.Categorical(logits=logits)
                action=policy.sample();lp=policy.log_prob(action)
            previous=navigation_potential(env)
            _,reward,done,info=env.step(np.column_stack((action.numpy(),enemy_actions())),return_observation=False)
            current=navigation_potential(env)
            if decisive:shaped=decisive_reward(previous,current,reward[:,0],done,info['censored'],env.time,env.max_seconds,info['hits'])
            else:shaped=active_reward(previous,current,reward[:,0],done&~info['censored'],env.time,env.max_seconds)
            learning=torch.from_numpy(shaped)
            cut=np.flatnonzero(done&info['censored'])
            if len(cut) and not decisive:
                with torch.no_grad():learning[cut]+=.995*model(own_observations(cut))[1]
            observations.append(obs);actions.append(action);log_probs.append(lp);rewards.append(learning);values.append(value);terminals.append(torch.from_numpy(done))
            finished=np.flatnonzero(done)
            if len(finished):
                outcomes=info['outcome'][finished];cuts=info['censored'][finished]
                pool.record(assigned[finished].tolist(),outcomes.tolist(),cuts.tolist())
                if expert is not None:expert.settle(finished,outcomes,cuts)
                wins+=int(((outcomes>0)&~cuts).sum());losses+=int(((outcomes<0)&~cuts).sum());draws+=int(((outcomes==0)&~cuts).sum());censored+=int(cuts.sum());episodes+=len(finished)
                if rules:rules.reset(finished)
                if hybrid:hybrid.reset(finished)
                env.reset(finished,return_observation=False);assigned[finished]=pool.assign(len(finished),limits=limits,active=assigned[~done])
            steps+=batch
            if time.monotonic()>=end:break
        with torch.no_grad():last=model(own_observations())[1]
        adv,returns=generalized_advantage(torch.stack(rewards),torch.stack(values),torch.stack(terminals),last)
        bx=torch.cat(observations);ba_choice=torch.cat(actions);blp=torch.cat(log_probs);br=returns.flatten();ba=adv.flatten();ba=(ba-ba.mean())/(ba.std(unbiased=False)+1e-6)
        model.train();kl=0.
        for epoch in range(3):
            for ids in np.array_split(rng.permutation(len(bx)),max(1,math.ceil(len(bx)/512))):
                logits,value=model(bx[ids]);dist=torch.distributions.Categorical(logits=logits)
                new_lp=dist.log_prob(ba_choice[ids]);ratio=(new_lp-blp[ids]).exp()
                policy_loss=-torch.minimum(ratio*ba[ids],ratio.clamp(.8,1.2)*ba[ids]).mean()
                anchor_ids=rng.integers(len(anchor_x),size=min(256,len(anchor_x)))
                anchor_logits=model(anchor_x[anchor_ids])[0]
                anchor_move=torch.logaddexp(anchor_logits[:,:9],anchor_logits[:,9:])
                anchor=F.cross_entropy(anchor_move,anchor_y[anchor_ids])
                loss=policy_loss+.3*F.mse_loss(value,br[ids])-.008*dist.entropy().mean()+(.06 if model.joint else .12)*anchor
                if reference is not None:
                    with torch.no_grad():target=reference(bx[ids])[0].softmax(dim=-1)
                    loss+=joint_anchor_weight*F.kl_div(logits.log_softmax(dim=-1),target,reduction='batchmean')
                if expert:
                    examples,labels=map(torch.from_numpy,expert.sample(rng,128))
                    imitation=F.cross_entropy(model(examples)[0],labels,reduction='none')
                    weights=1+2*(labels>=9).float()
                    loss+=rule_imitation_weight*(weights*imitation).sum()/weights.sum()
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
                kl=float((blp[ids]-new_lp).mean().item())
            if kl>.03 or time.monotonic()>=end:break
        update+=1
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):raise FloatingPointError('non-finite league weights; no checkpoint promoted')
        if update%10==0:
            row=dict(update=update,steps=steps,episodes=episodes,wins=wins,losses=losses,draws=draws,censored=censored,elapsed=time.monotonic()-started,kl=kl)
            if expert is not None:row.update(rule_examples=len(expert),rule_examples_seen=expert.examples_seen)
            history.append(row);print(json.dumps(row),flush=True);model.export(out,metadata())
        if update%history_interval==0:
            folder=out.with_suffix('')/'history';folder.mkdir(parents=True,exist_ok=True);path=folder/f'update-{update:06d}.npz'
            model.export(path,metadata('adaptive-league-history'));name=f'history-{update:06d}'
            if pool.add(name,in_use=set(assigned),identity=dict(file_identity(path),feature_mode=actor_mode,action_mode=action_mode,route_model_sha256=route_sha)):
                frozen[name]=(load_actor(path),actor_mode,RouteObservations(route_network) if route_sha else None)
                frozen={key:value for key,value in frozen.items() if key in pool.members}
    model.export(out,metadata())
    portable=load_actor(out)
    evidence=dict(updates=update,episodes=episodes,settled_episodes=wins+losses+draws,
                  pool_stats_match=pool.totals==dict(wins=wins,losses=losses,draws=draws,censored=censored) and sum(pool.totals.values())==episodes,
                  model_loadable=bool(np.isfinite(portable.predict(np.zeros(96,dtype=np.float32))).all()))
    if rules:evidence['tactical_rule_decisions']=rules.decisions
    if hybrid:evidence['hybrid_controller_decisions']=hybrid.decisions
    if expert is not None:evidence['rule_examples_seen']=expert.examples_seen
    evidence['passed']=training_smoke_ok(evidence) and all(controller.decisions>0 for controller in (rules,hybrid) if controller)
    report=dict(metadata(),status=status,elapsed=time.monotonic()-started,episodes=episodes,wins=wins,losses=losses,draws=draws,censored=censored,
                official_strength='unmeasured',environment='approximate standard shells, no specials or official Laika',model=file_identity(out),pool=pool.report(),smoke_evidence=evidence,history=history,
                resource_observation=copy.deepcopy(getattr(resource_check,'evidence',{})))
    write_journal(out.with_suffix('.json'),report);return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--initial',type=Path,required=True);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--opponent',type=Path,action='append',default=[]);parser.add_argument('--seconds',type=int,default=1200);parser.add_argument('--batch',type=int,default=64);parser.add_argument('--seed',type=int,default=271);parser.add_argument('--deadline',required=True)
    parser.add_argument('--rule-lanes',type=int,default=0);parser.add_argument('--rule-period',type=int,default=5)
    parser.add_argument('--maze-route',type=Path);parser.add_argument('--generated-layouts',type=int,default=0)
    parser.add_argument('--max-updates',type=int);parser.add_argument('--learning-rate',type=float,default=.00015)
    parser.add_argument('--stop-file',type=Path)
    parser.add_argument('--joint-anchor-weight',type=float,default=.08);parser.add_argument('--history-interval',type=int,default=40)
    parser.add_argument('--reward-version',choices=('active-v1','decisive-v2'),default='active-v1')
    parser.add_argument('--rule-imitation-weight',type=float,default=0.)
    parser.add_argument('--opponent-hybrid',type=Path);parser.add_argument('--hybrid-lanes',type=int,default=0)
    args=parser.parse_args();end=datetime.fromisoformat(args.deadline.replace('Z','+00:00'))
    if end.utcoffset() is None:parser.error('Use a timezone-aware deadline.')
    deadline=end.timestamp()
    if (args.seconds<=0 or not 1<=args.batch<=128 or time.time()>=deadline-30
            or not 0<=args.generated_layouts<=24 or not 0<=args.rule_lanes<=args.batch
            or not 1<=args.rule_period<=20 or not 0<args.learning_rate<=.001
            or not 0<=args.joint_anchor_weight<=2 or not 1<=args.history_interval<=200
            or not 0<=args.rule_imitation_weight<=1 or (args.rule_imitation_weight and not args.rule_lanes)
            or not 0<=args.hybrid_lanes<=args.batch or bool(args.hybrid_lanes)!=bool(args.opponent_hybrid)
            or (args.max_updates is not None and args.max_updates<1)):
        parser.error('No valid bounded training budget.')
    if args.out.exists() or args.out.with_suffix('').exists():raise FileExistsError('choose a new output; existing evidence is never overwritten')
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.artifacts import freeze_sources
    import msvcrt
    gate=FightingIdle()
    def check():
        allowed=(args.stop_file is None or not args.stop_file.exists()) and gate()
        check.evidence=gate.evidence
        return allowed
    if not check():raise RuntimeError('worker stopped, fighting worker, low memory or unavailable resource observation')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    args.out.parent.mkdir(parents=True,exist_ok=True);(ROOT/'experiments').mkdir(exist_ok=True)
    with (ROOT/'experiments/neural-training.lock').open('a+b') as lock,(ROOT/'experiments/official-ai-desktop.lock').open('a+b') as game:
        for stream in (lock,game):stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        archive=args.out.with_suffix('');archive.mkdir()
        inputs=[args.initial,*args.opponent]
        if args.maze_route:inputs.append(args.maze_route)
        if args.opponent_hybrid:inputs.append(args.opponent_hybrid)
        manifest=freeze_sources(archive,model_paths=inputs)
        path=Path(__file__);relative=str(path.relative_to(ROOT));raw=path.read_bytes();target=archive/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw);manifest[relative]=file_identity(path)['sha256']
        (archive/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        (archive/'training-input.json').write_text(json.dumps(dict(args={key:str(value) if isinstance(value,Path) else [str(v) for v in value] if isinstance(value,list) else value for key,value in vars(args).items()},dataset=file_identity(args.data)),indent=2),encoding='utf8')
        result=train(args.initial,args.out,args.data,args.opponent,args.seconds,args.batch,args.seed,deadline,check,
                     rule_lanes=args.rule_lanes,rule_period=args.rule_period,maze_route=args.maze_route,
                     generated_layouts=args.generated_layouts,max_updates=args.max_updates,learning_rate=args.learning_rate,
                     joint_anchor_weight=args.joint_anchor_weight,history_interval=args.history_interval,reward_version=args.reward_version,
                     rule_imitation_weight=args.rule_imitation_weight,hybrid_opponent=args.opponent_hybrid,
                     hybrid_lanes=args.hybrid_lanes)
    print(json.dumps({key:value for key,value in result.items() if key not in ('history','pool')}),flush=True)


if __name__=='__main__':main()
