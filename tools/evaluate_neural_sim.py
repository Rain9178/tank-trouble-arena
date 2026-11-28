"""Frozen actor evaluation and deterministic action replay in the approximate arena."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.neural.fast_env import FastArena,maze_layout
from src.neural.loading import load_actor as NumpyPolicy
from src.neural.features import MOVES


def state_hash(env,lane=None):
    h=hashlib.sha256()
    for x in (env.positions,env.angles,env.alive,env.bullets,env.active,env.deadly):
        h.update(np.ascontiguousarray(x if lane is None else x[lane:lane+1]).tobytes())
    return h.hexdigest()


def record_example(path,seed=9001,steps=600,model=None,trigger_mode='canonical'):
    feature_mode=model.metadata.get('feature_mode','navigation') if model else 'navigation'
    env=FastArena(1,seed=seed,feature_mode=feature_mode,trigger_mode=trigger_mode);actions=[];hashes=[];rows=[];rng=np.random.default_rng(seed+1)
    for tick in range(steps):
        own=actor_action(model,env.observe(0),rng) if model else env.rule_actions(0)
        pair=np.column_stack((own,env.rule_actions(1,'evader')));actions.append(pair[0].tolist())
        _,r,done,info=env.step(pair);hashes.append(state_hash(env));move,turn=MOVES[int(own[0]%9)]
        rows.append(dict(t=(tick+1)*.05,origin='approximate-simulator',snapshot=env.snapshot(),action=dict(move=move,turn=turn,fire=bool(own[0]>=9)),search=dict(mode='simulated-standard-shells')))
        if done[0]:break
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(seed=seed,actions=actions,hashes=hashes,feature_mode=feature_mode,trigger_mode=trigger_mode,environment=env.VERSION if trigger_mode=='canonical' else 'approximate-standard-shells-v1',source_sha256=hashlib.sha256((ROOT/'src/neural/fast_env.py').read_bytes()).hexdigest())),encoding='utf8')
    path.with_name('observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    return dict(steps=len(actions),reproduced=verify_example(path))


def verify_example(path):
    data=json.loads(Path(path).read_text(encoding='utf8'));env=FastArena(1,seed=data['seed'],feature_mode=data.get('feature_mode','navigation'),trigger_mode=data.get('trigger_mode','legacy-edge'))
    for pair,expected in zip(data['actions'],data['hashes']):
        env.step(np.array([pair]))
        if state_hash(env)!=expected:return False
    return len(data['actions'])==len(data['hashes'])


def sample(output,rng):
    logits=output[:,:9];p=np.exp(logits-logits.max(axis=-1,keepdims=True));p/=p.sum(axis=-1,keepdims=True)
    movement=(p.cumsum(axis=-1)<rng.random((len(p),1))).sum(axis=-1).clip(0,8)
    fire=rng.random(len(p))<1/(1+np.exp(-np.clip(output[:,9],-30,30)))
    return movement+fire.astype(int)*9


def actor_action(model,observation,rng):
    output=model.predict(observation)
    if model.metadata.get('action_mode')=='joint-greedy':return output.argmax(axis=-1)
    if model.metadata.get('action_mode','sampled')=='greedy':return output[:,:9].argmax(axis=-1)+(output[:,9]>=0).astype(int)*9
    return sample(output,rng)


def evaluate(model_path,seed=9001,batch=32):
    model=NumpyPolicy(model_path);rng=np.random.default_rng(seed);results=[];started=time.monotonic()
    for style in ('pursuer','evader'):
        env=FastArena(batch,seed=seed,layouts=[maze_layout(6,4,s) for s in (9101,9102,9103,9104)],max_seconds=45,feature_mode=model.metadata.get('feature_mode','navigation'))
        for tick in range(1000):
            own=actor_action(model,env.observe(0),rng);_,reward,done,info=env.step(np.column_stack((own,env.rule_actions(1,style))))
            if done.all():break
        results.append(dict(opponent=style,wins=int((env.outcome>0).sum()),losses=int((env.outcome<0).sum()),draws=int(((env.outcome==0)&env.done&~env.censored).sum()),censored=int(env.censored.sum()),unfinished=int((~env.done).sum())))
    return dict(model=str(model_path),model_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),seed=seed,elapsed=time.monotonic()-started,
                policy=model.metadata.get('action_mode','sampled')+' actor, no live physics shield',feature_mode=model.metadata.get('feature_mode','navigation'),environment='approximate standard shells; NOT official Laika',results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=9001);p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    from tools.fighting_idle import FightingIdle
    import msvcrt
    if not FightingIdle()():raise RuntimeError('fighting worker busy or unavailable')
    with (ROOT/'experiments/official-ai-desktop.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        result=evaluate(a.model,a.seed,a.batch)
        a.out.mkdir(parents=True,exist_ok=False);(a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        result['example']=record_example(a.out/'episode.json',seed=a.seed,model=NumpyPolicy(a.model))
        from tools.official_ai.replay_export import export
        export(a.out/'observations.jsonl',a.out/'replay.html')
    print(json.dumps(result),flush=True)
