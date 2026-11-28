"""Bounded behavior cloning and PPO league; simulator results are not Laika wins."""
from pathlib import Path
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from src.neural.network import make_network,export_numpy,NumpyPolicy
from src.neural.features import SCHEMA
from tools.stream_records import file_identity,iter_records

def budget(seconds,deadline=None):
    remaining=float('inf') if deadline is None else deadline-time.time()-30
    return time.monotonic()+max(0,min(seconds,remaining))


def load_torch(path):
    portable=NumpyPolicy(path);model=make_network()
    state={}
    for i,(w,b) in zip((0,2,4),portable.weights):state[f'{i}.weight']=torch.from_numpy(w);state[f'{i}.bias']=torch.from_numpy(b)
    model.load_state_dict(state);return model


def train_bc(data,out,seconds=240,epochs=160,seed=71,resource_check=None,deadline=None):
    torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed);started=time.monotonic();end=budget(seconds,deadline)
    with np.load(data,allow_pickle=False) as d:arrays={k:d[k].copy() for k in d.files}
    feature_mode=str(arrays.get('feature_mode','navigation'));data_sha256=file_identity(data)['sha256']
    train=np.flatnonzero(arrays['split']==0);valid=np.flatnonzero(arrays['split']==1)
    if not len(train) or not len(valid):raise ValueError('need independent training and validation sessions')
    x=torch.from_numpy(arrays['x']);move=torch.from_numpy(arrays['move']).long();fire=torch.from_numpy(arrays['fire']).float()
    value=torch.from_numpy(arrays['value']).float();model=make_network();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    counts=np.bincount(arrays['move'][train],minlength=9);weights=np.sqrt(max(1,counts.max())/np.maximum(counts,1));weights=np.minimum(weights,5)
    class_weight=torch.tensor(weights,dtype=torch.float32);positives=fire[train].sum().item()
    pos_weight=torch.tensor(min(8.,max(1.,(len(train)-positives)/max(1,positives))))
    best=float('inf');history=[];status='complete';last_check=-100
    def loss(y,ids):
        result=F.cross_entropy(y[:,:9],move[ids],weight=class_weight)+.25*F.binary_cross_entropy_with_logits(y[:,9],fire[ids],pos_weight=pos_weight)
        mask=torch.isfinite(value[ids])
        if mask.any():result=result+.03*F.mse_loss(torch.tanh(y[mask,10]),value[ids][mask])
        return result
    for epoch in range(epochs):
        if time.monotonic()>=end:status='budget_stopped';break
        if resource_check and time.monotonic()-last_check>10:
            last_check=time.monotonic()
            if not resource_check():status='resource_busy';break
        model.train()
        for ids in np.array_split(rng.permutation(train),max(1,math.ceil(len(train)/512))):
            optimizer.zero_grad();l=loss(model(x[ids]),ids);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        model.eval()
        with torch.no_grad():
            yt=model(x[train]);yv=model(x[valid]);v=loss(yv,valid).item()
            record=dict(epoch=epoch+1,validation_loss=v,train_accuracy=(yt[:,:9].argmax(-1)==move[train]).float().mean().item(),
                validation_accuracy=(yv[:,:9].argmax(-1)==move[valid]).float().mean().item(),validation_fire_rate=torch.sigmoid(yv[:,9]).mean().item())
        history.append(record)
        if v<best:
            best=v;export_numpy(model,out,dict(stage='behavior-cloning',seed=seed,epoch=epoch+1,dataset_sha256=data_sha256,feature_mode=feature_mode,action_mode='greedy'))
        if epoch%10==0:print(json.dumps(record),flush=True)
    if not Path(out).exists():raise RuntimeError('training stopped before any checkpoint could be saved')
    chosen=NumpyPolicy(out)
    report=dict(stage='behavior-cloning',status=status,seed=seed,elapsed=time.monotonic()-started,epochs=len(history),train_rows=len(train),validation_rows=len(valid),
                validation_used_for_gradients=False,train_accuracy=float((chosen.predict(arrays['x'][train])[:,:9].argmax(-1)==arrays['move'][train]).mean()),
                validation_accuracy=float((chosen.predict(arrays['x'][valid])[:,:9].argmax(-1)==arrays['move'][valid]).mean()),history=history,
                model=str(out),model_sha256=hashlib.sha256(Path(out).read_bytes()).hexdigest(),feature_mode=feature_mode,official_strength='unmeasured')
    Path(out).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report


def generalized_advantage(rewards,values,terminals,last_value,gamma=.995,lam=.95):
    advantage=torch.zeros_like(rewards);last=torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        next_value=last_value if t==len(rewards)-1 else values[t+1]
        mask=(~terminals[t]).float();delta=rewards[t]+gamma*next_value*mask-values[t]
        last=delta+gamma*lam*mask*last;advantage[t]=last
    return advantage,advantage+values


def distributions(output):return torch.distributions.Categorical(logits=output[:,:9]),torch.distributions.Bernoulli(logits=output[:,9])


def training_layouts(data,limit=12):
    """Only training-session geometry; validation sessions stay untouched."""
    base=[(0,0,60,.8),(0,39.2,60,40),(0,0,.8,40),(59.2,0,60,40)]
    layouts=[base,base+[(19.6,.8,20.4,20.4),(39.6,19.6,40.4,39.2)],base+[(.8,19.6,30.4,20.4),(39.6,9.6,40.4,39.2)]]
    from src.neural.fast_env import maze_layout
    layouts += [maze_layout(6,4,seed) for seed in (111,112,113)]
    manifest=Path(data).with_suffix('.json')
    if not manifest.exists():return layouts
    evidence=json.loads(manifest.read_text(encoding='utf8'))
    if evidence.get('format')=='headless-teacher-v1':
        if evidence.get('dataset_sha256')!=file_identity(data)['sha256']:raise ValueError('headless teacher dataset drifted')
        return (layouts+evidence['training_layouts'])[:limit]
    seen=set()
    for source in evidence.get('sources',[]):
        if source.get('split')!='train':continue
        if file_identity(source['path'])['sha256']!=source.get('sha256'):raise ValueError('frozen training geometry source drifted')
        for row in iter_records(source['path']):
                s=row.get('snapshot')
                if not s or len(s.get('tanks',[]))!=2 or s['round_id'] in seen:continue
                seen.add(s['round_id']);walls=[]
                for polygon in s.get('walls',[]):
                    xs,ys=zip(*polygon);walls.append((min(xs),min(ys),max(xs),max(ys)))
                if walls:layouts.append(walls)
                if len(layouts)>=limit:return layouts
    return layouts


def train_ppo(initial,out,data,seconds=1200,seed=171,batch=32,resource_check=None,deadline=None,feature_mode=None,reward_version='terminal'):
    from src.neural.fast_env import FastArena
    from src.neural.objectives import navigation_potential,active_reward
    torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed);started=time.monotonic();end=budget(seconds,deadline)
    feature_mode=feature_mode or NumpyPolicy(initial).metadata.get('feature_mode','navigation')
    if NumpyPolicy(initial).metadata.get('feature_mode','navigation')!=feature_mode:raise ValueError('checkpoint feature mode differs from training actor')
    if reward_version not in ('terminal','active-v1'):raise ValueError('unknown reward version')
    with np.load(data,allow_pickle=False) as d:
        dataset_mode=str(d['feature_mode']) if 'feature_mode' in d else 'navigation'
        if dataset_mode!=feature_mode:raise ValueError('dataset feature mode differs from training actor')
    model=load_torch(initial);opponents=[copy.deepcopy(model).eval()];optimizer=torch.optim.AdamW(model.parameters(),lr=.00015)
    layouts=training_layouts(data)
    Path(out).with_suffix('.layouts.json').write_text(json.dumps(layouts),encoding='utf8')
    env=FastArena(batch,seed=seed,layouts=layouts,max_seconds=40,feature_mode=feature_mode)
    with np.load(data,allow_pickle=False) as d:
        ids=np.flatnonzero(d['split']==0);anchor_x=torch.from_numpy(d['x'][ids].copy());anchor_y=torch.from_numpy(d['move'][ids].copy()).long()
    history=[];steps=0;episodes=0;status='budget_stopped';wins=losses=draws=censored=0;last_check=-100;update=0
    initial_sha256=file_identity(initial)['sha256']
    def checkpoint(stage='ppo-approximate-league',**extra):
        return dict(stage=stage,seed=seed,steps=steps,initial_sha256=initial_sha256,feature_mode=feature_mode,reward_version=reward_version,action_mode='sampled',environment_version=env.VERSION,trigger_mode=env.trigger_mode,**extra)
    while time.monotonic()<end:
        if resource_check and time.monotonic()-last_check>10:
            last_check=time.monotonic()
            if not resource_check():status='resource_busy';break
        observations=[];actions=[];fire_actions=[];log_probs=[];rewards=[];values=[];terminals=[]
        model.eval()
        for tick in range(128):
            obs=torch.from_numpy(env.observe(0));enemy_obs=torch.from_numpy(env.observe(1))
            with torch.no_grad():
                output=model(obs);move_dist,fire_dist=distributions(output);move=move_dist.sample();fire=fire_dist.sample()
                lp=move_dist.log_prob(move)+fire_dist.log_prob(fire)
                enemy=opponents[(update//8)%len(opponents)](enemy_obs);em,ef=distributions(enemy)
                foe=(em.sample()+9*ef.sample().long()).numpy()
            # Half the lanes play rule styles; half play frozen network history.
            rules=env.rule_actions(1,'evader' if update%2 else 'pursuer');foe[:batch//2]=rules[:batch//2]
            previous=navigation_potential(env) if reward_version=='active-v1' else None
            _,reward,done,info=env.step(np.column_stack(((move+fire.long()*9).numpy(),foe)))
            shaped=(active_reward(previous,navigation_potential(env),reward[:,0],done&~info['censored'],env.time,env.max_seconds)
                    if previous is not None else reward[:,0].copy())
            learning_reward=torch.from_numpy(shaped)
            truncated=np.flatnonzero(done&info['censored'])
            if len(truncated):
                with torch.no_grad():learning_reward[truncated]+=.995*model(torch.from_numpy(env.observe(0)[truncated]))[:,10]
            observations.append(obs);actions.append(move);fire_actions.append(fire);log_probs.append(lp);rewards.append(learning_reward);values.append(output[:,10]);terminals.append(torch.from_numpy(done))
            ids=np.flatnonzero(done)
            if len(ids):
                wins+=int((info['outcome'][ids]>0).sum());losses+=int((info['outcome'][ids]<0).sum());draws+=int(((info['outcome'][ids]==0)&~info['censored'][ids]).sum());censored+=int(info['censored'][ids].sum())
                episodes+=len(ids);env.reset(ids)
            steps+=batch
            if time.monotonic()>=end:break
        with torch.no_grad():last=model(torch.from_numpy(env.observe(0)))[:,10]
        adv,returns=generalized_advantage(torch.stack(rewards),torch.stack(values),torch.stack(terminals),last)
        bx=torch.cat(observations);bm=torch.cat(actions);bf=torch.cat(fire_actions);blp=torch.cat(log_probs);br=returns.flatten();ba=adv.flatten();ba=(ba-ba.mean())/(ba.std()+1e-6)
        model.train();mean_loss=0.;kl=0.
        for epoch in range(3):
            for ids in np.array_split(rng.permutation(len(bx)),max(1,math.ceil(len(bx)/512))):
                y=model(bx[ids]);md,fd=distributions(y);new_lp=md.log_prob(bm[ids])+fd.log_prob(bf[ids]);ratio=(new_lp-blp[ids]).exp()
                policy=-torch.minimum(ratio*ba[ids],ratio.clamp(.8,1.2)*ba[ids]).mean()
                anchor_ids=rng.integers(len(anchor_x),size=min(256,len(anchor_x)))
                anchor=F.cross_entropy(model(anchor_x[anchor_ids])[:,:9],anchor_y[anchor_ids])
                loss=policy+.3*F.mse_loss(y[:,10],br[ids])-.008*(md.entropy()+fd.entropy()).mean()+.12*anchor
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
                mean_loss+=loss.item();kl=float((blp[ids]-new_lp).mean().item())
            if kl>.03:break
        update+=1
        if update%10==0:
            r=dict(update=update,steps=steps,episodes=episodes,wins=wins,losses=losses,draws=draws,censored=censored,elapsed=time.monotonic()-started,kl=kl)
            history.append(r);print(json.dumps(r),flush=True)
            export_numpy(model,out,checkpoint())
        if update%40==0:
            history_dir=Path(out).with_suffix('')/'history';history_dir.mkdir(parents=True,exist_ok=True)
            export_numpy(model,history_dir/f'update-{update:06d}.npz',checkpoint('ppo-history',update=update))
            opponents.append(copy.deepcopy(model).eval());opponents=opponents[-4:]
    export_numpy(model,out,checkpoint())
    report=dict(stage='ppo-approximate-league',status=status,seed=seed,elapsed=time.monotonic()-started,steps=steps,episodes=episodes,wins=wins,losses=losses,draws=draws,censored=censored,
                history=history,model_sha256=hashlib.sha256(Path(out).read_bytes()).hexdigest(),feature_mode=feature_mode,reward_version=reward_version,environment_version=env.VERSION,trigger_mode=env.trigger_mode,official_strength='unmeasured',environment='approximate standard shells; no specials',layouts=len(layouts),censored_bootstrap=True,opponents='frozen neural history and pursuer/evader proxies, NOT official Laika or full strong planner')
    Path(out).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('bc','ppo'));p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--initial',type=Path);p.add_argument('--seconds',type=int,default=240);p.add_argument('--epochs',type=int,default=160);p.add_argument('--seed',type=int,default=71);p.add_argument('--batch',type=int,default=32);p.add_argument('--deadline',help='ISO UTC end, e.g. 2026-11-21T19:00:00Z')
    p.add_argument('--feature-mode',choices=('navigation','direct-opponent'));p.add_argument('--reward-version',choices=('terminal','active-v1'),default='terminal')
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    from tools.fighting_idle import FightingIdle
    import msvcrt
    gate=FightingIdle()
    if not gate():raise RuntimeError('fighting worker active or observation unavailable')
    lockpath=ROOT/'experiments/neural-training.lock';lockpath.parent.mkdir(exist_ok=True)
    with lockpath.open('a+b') as lock,(ROOT/'experiments/official-ai-desktop.lock').open('a+b') as game_lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        game_lock.seek(0);msvcrt.locking(game_lock.fileno(),msvcrt.LK_NBLCK,1)
        from tools.official_ai.artifacts import freeze_sources
        archive=a.out.with_suffix('');archive.mkdir(parents=True,exist_ok=False)
        freeze_sources(archive,model_paths=[a.initial] if a.initial else ())
        (archive/'training-input.json').write_text(json.dumps(dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest()),indent=2),encoding='utf8')
        deadline=datetime.fromisoformat(a.deadline.replace('Z','+00:00')).timestamp() if a.deadline else None
        result=(train_bc(a.data,a.out,a.seconds,a.epochs,a.seed,gate,deadline) if a.stage=='bc' else train_ppo(a.initial,a.out,a.data,a.seconds,a.seed,a.batch,gate,deadline,a.feature_mode,a.reward_version))
    print(json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)
