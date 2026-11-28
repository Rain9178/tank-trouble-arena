"""Deterministic receding-horizon search over movement and opponent futures."""
from collections import deque
import math
import time
from src.arena import Action
from src.botgeom import line_clear, bank_angle
from .model import FORWARD, BACK, TURN
from .shots import find_shot_angle

DEFAULT_WEIGHTS=dict(progress=2.0, aim=1.8, clearance=2.2, hit=1500., loss=4000., stall=4.)


def error(target,current):return (target-current+math.pi)%(2*math.pi)-math.pi
def heading(x,y):return math.atan2(x,-y)
def sign(x,dead=.08):return 1 if x>dead else -1 if x<-dead else 0


class Navigator:
    def __init__(self,walls):
        self.walls=walls
        self.padded=[(a-2.65,b-2.65,c+2.65,d+2.65) for a,b,c,d in walls]
        self.edges={}
        if not walls:return
        maxx=max(c for a,b,c,d in walls);maxy=max(d for a,b,c,d in walls)
        points={(i,j):(i*10+5,j*10+5) for i in range(max(1,int(maxx/10))) for j in range(max(1,int(maxy/10)))}
        points={k:p for k,p in points.items() if all(not(a<p[0]<c and b<p[1]<d) for a,b,c,d in self.padded)}
        for k,p in points.items():
            self.edges[k]=[q for q in ((k[0]-1,k[1]),(k[0]+1,k[1]),(k[0],k[1]-1),(k[0],k[1]+1)) if q in points and line_clear(p,points[q],self.padded)]

    def goal(self,start,enemy):
        if not self.walls or line_clear(start,enemy,self.padded):return enemy
        origin=(int(start[0]//10),int(start[1]//10));target=(int(enemy[0]//10),int(enemy[1]//10))
        costs={target:0};queue=deque([target])
        while queue:
            p=queue.popleft()
            for q in self.edges.get(p,[]):
                if q not in costs:costs[q]=costs[p]+1;queue.append(q)
        options=[origin]+self.edges.get(origin,[])
        options=[q for q in options if q in costs]
        if not options:return start
        # First regain cell center before trying to turn around a wall corner.
        best=min(options,key=lambda q:costs[q])
        p=(best[0]*10+5,best[1]*10+5)
        if line_clear(start,p,self.padded):return p
        return origin[0]*10+5,origin[1]*10+5


class Planner:
    def __init__(self,weights=None,horizon=.8):
        self.weights=DEFAULT_WEIGHTS | (weights or {})
        self.horizon=horizon;self.last={};self.navigator=None;self.map_key=None
        self.navigation_goal=None;self.goal_time=0;self.steering=0
        self.shot_cache=None;self.shot_time=-100;self.shot_angle=None

    def aim(self,world,side):
        me,enemy=world.tanks[side],world.tanks[1-side]
        distance=math.hypot(enemy.x-me.x,enemy.y-me.y)
        lead=min(.5,distance/18)
        target=(enemy.x+enemy.vx*lead*.65,enemy.y+enemy.vy*lead*.65)
        if line_clear((me.x,me.y),target,world.walls):return heading(target[0]-me.x,target[1]-me.y)
        a=bank_angle((me.x,me.y),(enemy.x,enemy.y),world.walls,.25)
        if a is not None:return a+math.pi/2
        key=(world.round_id,int(me.x//5),int(me.y//5),int(enemy.x//5),int(enemy.y//5))
        if key!=self.shot_cache or world.now-self.shot_time>1:
            self.shot_angle=find_shot_angle(world,side);self.shot_cache=key;self.shot_time=world.now
        return self.shot_angle

    def pursue(self,tank,goal,aim=None):
        dx,dy=goal[0]-tank.x,goal[1]-tank.y;distance=math.hypot(dx,dy)
        desired=heading(dx,dy) if distance>3 else aim if aim is not None else tank.angle
        e=error(desired,tank.angle)
        if abs(e)>2.0 and distance>5:
            return Action(-1,sign(error(desired+math.pi,tank.angle)))
        return Action(1 if distance>3 and abs(e)<1.15 else 0,sign(e))

    def opponent(self,world,side,kind,step):
        t=world.tanks[side];enemy=world.tanks[1-side]
        aim=heading(enemy.x-t.x,enemy.y-t.y)
        if kind==0:
            dot=t.vx*math.sin(t.angle)-t.vy*math.cos(t.angle)
            a=Action(sign(dot,2),sign(t.angular,1))
        elif kind==1:a=self.pursue(t,(enemy.x,enemy.y),aim)
        else:
            e=error(aim,t.angle)
            # Plausible lateral dodge/aim, not access to the real opponent policy.
            a=Action(-1 if math.dist((t.x,t.y),(enemy.x,enemy.y))<11 else 1,sign(e))
        fire=(t.weapon==-1 and step%6==0 and abs(error(aim,t.angle))<.18 and
              line_clear((t.x,t.y),(enemy.x,enemy.y),world.walls))
        return Action(a.move,a.turn,fire)

    def rollout(self,observed,side,first,goal,aim,kind):
        w=observed.copy();me0=observed.tanks[side];enemyid=observed.tanks[1-side].id
        minimum=10.;blocked=0.;steps=max(1,round(self.horizon/.05))
        startdist=math.dist((me0.x,me0.y),goal)
        initial_bullets=len(w.projectiles)
        for tick in range(steps):
            t=w.tanks[side];before=(t.x,t.y)
            turn_time=self.turn_duration(first,me0)
            active=min(.05,max(0,turn_time-tick*.05))
            move=Action(first.move,first.turn if active else 0)
            # A selected shot is a pulse at the present muzzle, not held autofire.
            own=Action(move.move,move.turn,first.fire and tick==0)
            foe=self.opponent(w,1-side,kind,tick)
            actions=[None,None];actions[side]=own;actions[1-side]=foe
            if 0<active<.05:
                w.step(actions,active)
                actions[side]=Action(first.move,0)
                actions[1-side]=Action(foe.move,foe.turn)
                w.step(actions,.05-active)
            else:w.step(actions,.05)
            if me0.id in w.dead:return -self.weights['loss'] + (tick/steps)*50,False,True
            if move.move and math.dist(before,(t.x,t.y))<.05:blocked+=1
            for b in w.projectiles:
                if b.owner!=t.id or b.deadly:
                    minimum=min(minimum,max(0,math.hypot(b.x-t.x,b.y-t.y)-2.8))
        t=w.tanks[side]
        progress=startdist-math.dist((t.x,t.y),goal)
        alignment=abs(error(aim,t.angle)) if aim is not None else 0
        score=(progress*self.weights['progress']-alignment*self.weights['aim']+
               minimum*self.weights['clearance']-blocked*self.weights['stall']-abs(first.turn)*.1)
        # Near misses have limited value; never treat them as kills.
        if first.fire and len(w.projectiles)>initial_bullets:
            foe=w.tanks[1-side]
            near=min((math.hypot(p.x-foe.x,p.y-foe.y) for p in w.projectiles if p.owner==t.id),default=30)
            score+=max(0,4-near)*1.5-1
        won=enemyid in w.dead
        return (self.weights['hit'] if won else score),won,False

    def turn_duration(self,action,tank):
        if not action.turn:return 0.
        gap=error(self.steering,tank.angle)
        if action.turn*gap>0:return max(.012,min(.12,abs(gap)/TURN))
        return .12

    def survive(self,observed,side):
        """Winning requires surviving the official three-second finishing window."""
        started=time.perf_counter();me=observed.tanks[side];best=None
        for move in (0,1,-1):
            for turn in (0,-1,1):
                w=observed.copy();minimum=20.;travel=0.;score=0
                for tick in range(24):
                    before=(w.tanks[side].x,w.tanks[side].y)
                    a=Action(move,turn if tick<3 else 0)
                    pair=[Action() for _ in w.tanks];pair[side]=a;w.step(pair,.05)
                    if me.id in w.dead:score=-10000+tick;break
                    t=w.tanks[side];travel+=math.dist(before,(t.x,t.y))
                    for p in w.projectiles:
                        if p.owner!=me.id or p.deadly:
                            minimum=min(minimum,math.hypot(p.x-t.x,p.y-t.y))
                    score=minimum*4+travel*.3-abs(turn)*.2
                if best is None or score>best[0]:best=score,Action(move,turn)
        self.last=dict(score=best[0],mode='post-kill-survival',decision_ms=(time.perf_counter()-started)*1000,
                       turn_seconds=.12,enemy_futures=0,scenarios=9,weights=dict(progress=.3,clearance=4.,aim=0.))
        return best[1]

    def shot_trial(self,observed,side,selected,goal,aim,kind):
        w=observed.copy();me=observed.tanks[side];foe=observed.tanks[1-side]
        if w.shoot(side) is None:return dict(win=False,loss=False)
        finishing=None;escape=None;death_tick=None
        for tick in range(60):
            if tick>=30 and finishing is None:break
            if finishing is not None:
                move=Action(escape.move,escape.turn if tick-death_tick<2 else 0)
            else:move=selected if tick<2 else self.pursue(w.tanks[side],goal,aim)
            foe_action=self.opponent(w,1-side,kind,tick) if foe.id not in w.dead else Action()
            pair=[None,None];pair[side]=Action(move.move,move.turn);pair[1-side]=Action(foe_action.move,foe_action.turn)
            w.step(pair,.1)
            if me.id in w.dead:return dict(win=False,loss=True)
            if foe.id in w.dead:
                if finishing is None:
                    finishing=w.now+3.;death_tick=tick
                    # Predict an escape, then replan the real escape on each
                    # observation. All currently observed bullets remain active.
                    escape=self.survive(w,side)
                if w.now+1e-8>=finishing:return dict(win=True,loss=False)
        return dict(win=False,loss=False)

    def decide(self,observed,side,allow_fire=True):
        started=time.perf_counter();me=observed.tanks[side]
        if me.locked or me.id in observed.dead:return Action()
        if len(observed.tanks)==1 or observed.tanks[1-side].id in observed.dead:return self.survive(observed,side)
        key=(observed.round_id,tuple(observed.walls))
        if key!=self.map_key:
            self.navigator=Navigator(observed.walls);self.map_key=key;self.navigation_goal=None
        foe=observed.tanks[1-side]
        goal=self.navigator.goal((me.x,me.y),(foe.x,foe.y))
        if self.navigation_goal is not None and observed.now-self.goal_time<3 and math.dist((me.x,me.y),self.navigation_goal)>1.8:
            if not line_clear((me.x,me.y),(foe.x,foe.y),self.navigator.padded):goal=self.navigation_goal
        if goal!=self.navigation_goal:self.navigation_goal=goal;self.goal_time=observed.now
        aim=self.aim(observed,side)
        if aim is None:aim=heading(goal[0]-me.x,goal[1]-me.y)
        self.steering=(aim if line_clear((me.x,me.y),(foe.x,foe.y),observed.walls)
                       else heading(goal[0]-me.x,goal[1]-me.y))
        ranked=[]
        for move in (0,1,-1):
            for turn in (0,-1,1):
                a=Action(move,turn)
                values=[self.rollout(observed,side,a,goal,aim,k)[0] for k in range(3)]
                value=min(values)*.65+sum(values)/len(values)*.35
                ranked.append((value,a))
        ranked.sort(key=lambda x:x[0],reverse=True)
        value,selected=ranked[0];fired=False
        if allow_fire and sum(p.owner==me.id for p in observed.projectiles)<5:
            wins=losses=0
            for kind in range(3):
                result=self.shot_trial(observed,side,selected,goal,aim,kind)
                wins+=result['win'];losses+=result['loss']
            if wins and not losses and value>-self.weights['loss']*.6:
                selected=Action(selected.move,selected.turn,True);fired=True
        self.last=dict(score=value,enemy_futures=3,scenarios=30,
                       decision_ms=(time.perf_counter()-started)*1000,goal=goal,aim=aim,fire=fired,
                       turn_seconds=self.turn_duration(selected,me),steering=self.steering,weights=dict(self.weights))
        return selected
