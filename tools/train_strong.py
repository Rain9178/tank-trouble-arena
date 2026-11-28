"""Single-process CPU parameter league, separate from official Laika evidence."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
from dataclasses import asdict
import json
import math
import random
import time
from src.arena import Action
from src.strong.model import World,Tank
from src.strong.planner import Planner,Navigator,DEFAULT_WEIGHTS,heading,error,sign
from src.strong.inputs import step_with_pulses
from src.botgeom import line_clear,bank_angle


def schedule(seed,games):
    rng=random.Random(seed);pool=rng.sample(range(1,2**30),games*2)
    return dict(train=pool[:games],evaluation=pool[games:])


def baseline(world,side,style,nav,tick):
    me,enemy=world.tanks[side],world.tanks[1-side]
    target=nav.goal((me.x,me.y),(enemy.x,enemy.y));aim=None
    visible=line_clear((me.x,me.y),(enemy.x,enemy.y),world.walls)
    if visible:aim=heading(enemy.x-me.x,enemy.y-me.y)
    elif style=='banker':
        a=bank_angle((me.x,me.y),(enemy.x,enemy.y),world.walls,.25)
        if a is not None:aim=a+math.pi/2
    desired=aim if aim is not None else heading(target[0]-me.x,target[1]-me.y)
    e=error(desired,me.angle);distance=math.dist((me.x,me.y),(enemy.x,enemy.y))
    move=1 if abs(e)<.9 and distance>9 else -1 if distance<7 else 0
    if style=='evader' and any(p.owner!=me.id and math.dist((p.x,p.y),(me.x,me.y))<9 for p in world.projectiles):move=-1
    return Action(move,sign(e,.1),tick%3==0 and aim is not None and abs(e)<.14)


def initial_world(seed,walls):
    rng=random.Random(seed);nav=Navigator(walls)
    cells=list(nav.edges) if nav.edges else [(x,y) for x in range(5) for y in range(4)]
    if len(cells)<2:raise ValueError('maze has fewer than two legal cells')
    a=rng.choice(cells);choices=[p for p in cells if abs(p[0]-a[0])+abs(p[1]-a[1])>=2]
    b=rng.choice(choices or [p for p in cells if p!=a])
    return World([Tank('candidate',a[0]*10+5,a[1]*10+5,rng.random()*math.tau),
                  Tank('opponent',b[0]*10+5,b[1]*10+5,rng.random()*math.tau)],walls,[],round_id=str(seed))


def episode_outcome(dead,finished):
    if len(dead)==2:return 'draw'
    if not finished:return 'censored'
    if 'opponent' in dead:return 'win'
    if 'candidate' in dead:return 'loss'
    return 'censored'


def episode(weights,seed,style,walls,deadline,max_steps=240,trace=False):
    world=initial_world(seed,walls);planner=Planner(weights);nav=Navigator(walls)
    record=[];times=[];startdist=math.dist((world.tanks[0].x,world.tanks[0].y),(world.tanks[1].x,world.tanks[1].y))
    finishing=None;tick=0;last_fire=-100;foe_survival=Planner()
    while tick<max_steps or finishing is not None:
        if time.monotonic()>=deadline:return None
        a=planner.decide(world,0)
        b=foe_survival.survive(world,1) if 'candidate' in world.dead and 'opponent' not in world.dead else baseline(world,1,style,nav,tick)
        fire=a.fire and world.now-last_fire>=.18
        if fire:last_fire=world.now
        a=Action(a.move,a.turn,fire)
        times.append(planner.last.get('decision_ms',0))
        if trace:record.append([asdict(a),asdict(b)])
        step_with_pulses(world,[a,b],[planner.last.get('turn_seconds',0),foe_survival.last.get('turn_seconds',.15) if 'candidate' in world.dead else .15],.15)
        tick+=1
        if len(world.dead)==2:break
        if world.dead:
            if finishing is None:finishing=world.now+3
            if world.now+1e-8>=finishing:break
    outcome=episode_outcome(world.dead,finishing is not None and world.now+1e-8>=finishing)
    win=outcome=='win';loss=outcome=='loss'
    enddist=math.dist((world.tanks[0].x,world.tanks[0].y),(world.tanks[1].x,world.tanks[1].y))
    result=dict(seed=seed,opponent=style,result=outcome,
                ticks=tick,simulated_seconds=world.now,finishing_complete=finishing is not None and world.now+1e-8>=finishing,fitness=(1 if win else -1 if loss else 0),
                distance_progress=startdist-enddist,decision_ms_mean=sum(times)/len(times))
    if trace:result['actions']=record
    return result


def train(seed=71,max_seconds=600,games=2,walls=None,resource_check=None):
    started=time.monotonic();max_seconds=min(600,max(0,max_seconds));deadline=started+max_seconds
    seeds=schedule(seed,games);walls=walls or []
    variants=[dict(DEFAULT_WEIGHTS),dict(DEFAULT_WEIGHTS,progress=3.4,aim=2.8),
              dict(DEFAULT_WEIGHTS,clearance=4,loss=6000),dict(DEFAULT_WEIGHTS,progress=1.2,aim=4.5)]
    report=dict(status='budget_exhausted',selected=None,games=[],seed=seed,schedule=seeds,
                max_seconds=max_seconds,environment='approximate official-scale polygon forecast; NOT official Laika',
                variants=variants,opponents=['banker','evader'],evaluation=[],promotion=False,
                evaluation_opponents=['pursuer','evader'],evaluation_map='unseen classic-v1 maze 2 scaled to official units')
    complete=True
    for index,weights in enumerate(variants):
        for opponent in report['opponents']:
            for game_seed in seeds['train']:
                if resource_check is not None and not resource_check():
                    report['status']='resource_busy';complete=False;break
                result=episode(weights,game_seed,opponent,walls,deadline)
                if result is None:complete=False;break
                result['candidate']=index;report['games'].append(result)
                print(json.dumps({'completed':len(report['games']),'candidate':index,'result':result['result']}),flush=True)
            if not complete:break
        if not complete:break
    if complete:
        scores=[sum(g['fitness'] for g in report['games'] if g['candidate']==i) for i in range(len(variants))]
        best=max(range(len(scores)),key=lambda i:(scores[i],-i));report['selected']=best
        from src.classic.levels import LEVELS,CELL
        eval_walls=[tuple(v*10/CELL for v in r) for r in LEVELS[1].walls]
        for opponent in report['evaluation_opponents']:
            for game_seed in seeds['evaluation']:
                if resource_check is not None and not resource_check():
                    report['status']='resource_busy';complete=False;break
                result=episode(variants[best],game_seed,opponent,eval_walls,deadline,trace=not report['evaluation'])
                if result is None:complete=False;break
                incumbent=result.copy() if best==0 else episode(variants[0],game_seed,opponent,eval_walls,deadline)
                if incumbent is None:complete=False;break
                result['incumbent_result']=incumbent['result'];result['incumbent_fitness']=incumbent['fitness']
                result['paired_delta']=result['fitness']-incumbent['fitness']
                report['evaluation'].append(result)
            if not complete:break
        report['status']='complete' if complete else 'evaluation_incomplete'
        report['promotion']=complete and best!=0 and sum(g['paired_delta'] for g in report['evaluation'])>0 and all(g['result']!='censored' and g['incumbent_result']!='censored' for g in report['evaluation'])
    report['elapsed']=time.monotonic()-started
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,default=600);p.add_argument('--games',type=int,default=2)
    p.add_argument('--snapshot',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=71)
    a=p.parse_args();walls=[]
    if a.snapshot:walls=World.from_snapshot(json.loads(a.snapshot.read_text(encoding='utf8'))).walls
    if a.out.exists():raise ValueError('choose a new training report filename')
    import msvcrt
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.artifacts import freeze_sources
    idle=FightingIdle()
    archive=a.out.with_suffix('');archive.mkdir(parents=True,exist_ok=False);freeze_sources(archive)
    with (ROOT/'experiments/official-ai-desktop.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        result=train(a.seed,a.seconds,a.games,walls,resource_check=idle)
    result['resource_observation']=idle.evidence
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('games','evaluation','variants')}),flush=True)
