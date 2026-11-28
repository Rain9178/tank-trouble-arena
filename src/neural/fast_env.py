"""Vectorized standard-shell training arena in official units.

This is an approximate simulator, not the official referee. Wall contacts use
OBB/AABB SAT, bullets use swept paths, and finishing lasts three seconds.
The optional observed projectile profiles round wall impacts, and v2 also
rounds shell contact with tank fixtures. Special weapons and Box2D tank contact
impulses are outside these profiles.
"""
import math
import numpy as np
from .features import FEATURES,MOVES
from .projectile_physics import (OBSERVED_LIFETIME, PROJECTILE_MODES, ROUNDED_CONTACT_MODE,
                                 STANDARD_RADIUS, WALL_CONTACT_ALLOWANCE, PolygonSweep)


def maze_layout(cols=6,rows=4,seed=111):
    rng=np.random.default_rng(seed);visited={(0,0)};stack=[(0,0)];openings=set()
    def edge(a,b):return tuple(sorted((a,b)))
    while stack:
        x,y=stack[-1];options=[(u,v) for u,v in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)) if 0<=u<cols and 0<=v<rows and (u,v) not in visited]
        if not options:stack.pop();continue
        other=options[int(rng.integers(len(options)))];openings.add(edge((x,y),other));visited.add(other);stack.append(other)
    for x in range(cols):
        for y in range(rows):
            for other in ((x+1,y),(x,y+1)):
                if other[0]<cols and other[1]<rows and rng.random()<.2:openings.add(edge((x,y),other))
    width,height=cols*10,rows*10
    walls=[(-.4,-.4,width+.4,.4),(-.4,height-.4,width+.4,height+.4),(-.4,-.4,.4,height+.4),(width-.4,-.4,width+.4,height+.4)]
    for x in range(1,cols):
        start=None
        for y in range(rows+1):
            closed=y<rows and edge((x-1,y),(x,y)) not in openings
            if closed and start is None:start=y
            if not closed and start is not None:walls.append((x*10-.4,start*10-.4,x*10+.4,y*10+.4));start=None
    for y in range(1,rows):
        start=None
        for x in range(cols+1):
            closed=x<cols and edge((x,y-1),(x,y)) not in openings
            if closed and start is None:start=x
            if not closed and start is not None:walls.append((start*10-.4,y*10-.4,x*10+.4,y*10+.4));start=None
    return walls


class FastArena:
    VERSION='approximate-standard-shells-v2-canonical-trigger'
    def __init__(self,batch=32,seed=71,layouts=None,max_seconds=60,feature_mode='navigation',trigger_mode='canonical',trace_hits=False,*,
                 projectile_mode='legacy',wall_polygons=None,kernel='numpy'):
        if feature_mode not in ('navigation','direct-opponent'):raise ValueError('unknown feature mode')
        if trigger_mode not in ('canonical','legacy-edge'):raise ValueError('unknown trigger mode')
        if projectile_mode not in PROJECTILE_MODES:raise ValueError('unknown projectile mode')
        if kernel not in ('numpy','native'):raise ValueError('unknown arena kernel')
        self.kernel=kernel
        self._native_kernel=None
        if kernel=='native':
            from .native_kernel import NativeArenaKernel
            self._native_kernel=NativeArenaKernel()
        self.trigger_mode=trigger_mode
        self.trace_hits=trace_hits
        self._hits=[]
        self.feature_mode=feature_mode
        self.batch=batch;self.rng=np.random.default_rng(seed);self.max_seconds=max_seconds
        self.layouts=layouts or [[(0,0,60,.8),(0,39.2,60,40),(0,0,.8,40),(59.2,0,60,40)]]
        self.projectile_mode=projectile_mode
        self.wall_polygons=wall_polygons
        if wall_polygons is not None and len(wall_polygons)!=len(self.layouts):
            raise ValueError('wall polygons must match the number of layouts')
        if projectile_mode!='legacy':
            from src.strong.model import rectangle
            polygons=wall_polygons if wall_polygons is not None else [[rectangle(wall) for wall in layout] for layout in self.layouts]
            self._projectile_walls=[PolygonSweep(layout) for layout in polygons]
            self.VERSION=f'{self.VERSION}-{projectile_mode}-projectiles'
        if projectile_mode==ROUNDED_CONTACT_MODE:
            from src.strong.model import BODY, TURRET
            self._projectile_hull=PolygonSweep((BODY, TURRET))
        self.wall_count=max(map(len,self.layouts));n=batch
        self.walls=np.full((n,self.wall_count,4),1e5,dtype=np.float32)
        self.positions=np.zeros((n,2,2),dtype=np.float32);self.angles=np.zeros((n,2),dtype=np.float32)
        self.velocity=np.zeros((n,2,2),dtype=np.float32);self.angular=np.zeros((n,2),dtype=np.float32)
        self.alive=np.ones((n,2),dtype=bool);self.time=np.zeros(n,dtype=np.float64);self.finish=np.full(n,np.inf,dtype=np.float64)
        self.done=np.zeros(n,dtype=bool);self.outcome=np.zeros(n,dtype=np.int8);self.censored=np.zeros(n,dtype=bool)
        self.bullets=np.zeros((n,10,2),dtype=np.float32);self.bullet_velocity=np.zeros_like(self.bullets)
        self.active=np.zeros((n,10),dtype=bool);self.deadly=self.active.copy();self.age=np.zeros((n,10),dtype=np.float64)
        self.owners=np.broadcast_to(np.repeat([0,1],5),(n,10));self.previous_fire=np.zeros((n,2),dtype=bool)
        self.layout_ids=np.zeros(n,dtype=int);self.nav_goal=np.zeros((n,2,2),dtype=np.float32);self.goal_time=np.full((n,2),-100.)
        self.navigation=[];self.navigation_costs=[]
        from collections import deque
        from src.strong.planner import Navigator
        for walls in self.layouts:
            nav=Navigator(walls);cols=max(1,int(max(w[2] for w in walls)/10));rows=max(1,int(max(w[3] for w in walls)/10))
            table=np.zeros((cols*rows,cols*rows,2),dtype=np.float32)
            distances=np.full((cols*rows,cols*rows),np.inf,dtype=np.float32)
            for tx in range(cols):
                for ty in range(rows):
                    target=(tx,ty);cost={target:0};queue=deque([target])
                    while queue:
                        cell=queue.popleft()
                        for other in nav.edges.get(cell,[]):
                            if other not in cost:cost[other]=cost[cell]+1;queue.append(other)
                    for ox in range(cols):
                        for oy in range(rows):
                            origin=(ox,oy);options=[q for q in [origin]+nav.edges.get(origin,[]) if q in cost]
                            best=min(options,key=lambda q:cost[q]) if options else origin
                            table[oy*cols+ox,ty*cols+tx]=(best[0]*10+5,best[1]*10+5)
                            distances[oy*cols+ox,ty*cols+tx]=cost.get(origin,np.inf)
            self.navigation.append((cols,rows,table))
            self.navigation_costs.append(distances)
        self.reset()

    def reset(self,indices=None,*,return_observation=True):
        ids=np.arange(self.batch) if indices is None else np.asarray(indices,dtype=int)
        for i in ids:
            self.layout_ids[i]=int(self.rng.integers(len(self.layouts)));layout=self.layouts[self.layout_ids[i]];self.walls[i]=1e5;self.walls[i,:len(layout)]=layout
            width=max(w[2] for w in layout);height=max(w[3] for w in layout)
            self.positions[i]=[[5,5],[max(5,width-5),max(5,height-5)]]
            self.angles[i]=self.rng.uniform(-math.pi,math.pi,2)
            self.active[i]=False;self.deadly[i]=False;self.age[i]=0;self.alive[i]=True
            self.time[i]=0;self.finish[i]=np.inf;self.done[i]=False;self.outcome[i]=0;self.censored[i]=False;self.previous_fire[i]=False
            # Cell centers are valid in mazes made of ten-metre cells.
            choices=[(x,y) for x in np.arange(5,width-1,10) for y in np.arange(5,height-1,10)]
            self.rng.shuffle(choices)
            for side in (0,1):
                for pos in choices:
                    self.positions[i,side]=pos
                    if not self._blocked(self.positions,self.angles)[i,side] and (side==0 or np.linalg.norm(self.positions[i,0]-pos)>7):break
        self.velocity[ids]=0;self.angular[ids]=0;self.goal_time[ids]=-100;self.update_goals()
        return self.observe(0) if return_observation else None

    def update_goals(self,force=False):
        if self._native_kernel is None:
            padded_lo=self.walls[...,:2]-2.65;padded_hi=self.walls[...,2:]+2.65
        else:
            deltas=self.positions[:,::-1]-self.positions
            direct_sides=~np.isfinite(self._native_kernel.nearest_wall(self.positions,deltas,self.walls,padding=2.65))
        for side in (0,1):
            p=self.positions[:,side];enemy=self.positions[:,1-side]
            if self._native_kernel is None:
                entry,_=self._entry(p[:,None,:],(enemy-p)[:,None,:],padded_lo,padded_hi)
                direct=~np.isfinite(entry).any(axis=-1)
            else:
                direct=direct_sides[:,side]
            desired=enemy.copy()
            absent=~self.alive[:,1-side];direct|=absent;desired[absent]=p[absent]
            for lid,(cols,rows,table) in enumerate(self.navigation):
                ids=np.flatnonzero((self.layout_ids==lid)&~direct)
                if not len(ids):continue
                cell=np.floor(p[ids]/10).astype(int);target=np.floor(enemy[ids]/10).astype(int)
                origin=np.clip(cell[:,1],0,rows-1)*cols+np.clip(cell[:,0],0,cols-1)
                dest=np.clip(target[:,1],0,rows-1)*cols+np.clip(target[:,0],0,cols-1)
                desired[ids]=table[origin,dest]
            retain=(np.linalg.norm(self.nav_goal[:,side]-p,axis=-1)>1.8)&(self.time-self.goal_time[:,side]<3)&~direct
            if force:retain[:]=False
            ids=~retain;self.nav_goal[ids,side]=desired[ids];self.goal_time[ids,side]=self.time[ids]

    def snapshot(self,index=0,side=0):
        ids=('sim-a','sim-b');tanks=[]
        for k in (0,1):
            if self.alive[index,k]:
                tanks.append(dict(id=ids[k],x=float(self.positions[index,k,0]),y=float(self.positions[index,k,1]),angle=float(self.angles[index,k]),
                                  vx=float(self.velocity[index,k,0]),vy=float(self.velocity[index,k,1]),angular=float(self.angular[index,k]),weapon=-1,locked=False))
        bullets=[dict(owner=ids[self.owners[index,j]],x=float(self.bullets[index,j,0]),y=float(self.bullets[index,j,1]),vx=float(self.bullet_velocity[index,j,0]),vy=float(self.bullet_velocity[index,j,1]),radius=.25,age=float(self.age[index,j]),deadly=bool(self.deadly[index,j])) for j in range(10) if self.active[index,j]]
        layout_id=self.layout_ids[index]
        walls=([[list(point) for point in polygon] for polygon in self.wall_polygons[layout_id]]
               if self.wall_polygons is not None else [[[a,b],[c,b],[c,d],[a,d]] for a,b,c,d in self.layouts[layout_id]])
        return dict(origin='approximate-simulator',version='index-YEK2KFUM.js',mode='client local',state='in round',own_id=ids[side],round_id=f'sim-{index}',
                    tanks=tanks,projectiles=bullets,walls=walls,upgrades=[],unsupported=[],scores=[],now=float(self.time[index]))

    def _blocked(self,p,a):
        c,s=np.cos(a),np.sin(a)
        if self._native_kernel is not None:
            blocked=self._native_kernel.blocked_walls(p,c,s,self.walls)
        else:
            w=self.walls[:,None,:,:];wc=(w[...,:2]+w[...,2:])/2;wh=(w[...,2:]-w[...,:2])/2
            blocked=np.zeros(a.shape,dtype=bool)
            for hx,hy,offset in ((1.5,2.,0.),(.35,.7,-2.)):
                center=p+np.stack((-s*offset,c*offset),axis=-1);d=wc-center[:,:,None,:]
                ac,ass=np.abs(c)[:,:,None],np.abs(s)[:,:,None]
                mask=(np.abs(d[...,0])<wh[...,0]+ac*hx+ass*hy)&(np.abs(d[...,1])<wh[...,1]+ass*hx+ac*hy)
                mask&=np.abs(d[...,0]*c[:,:,None]+d[...,1]*s[:,:,None])<hx+wh[...,0]*ac+wh[...,1]*ass
                mask&=np.abs(-d[...,0]*s[:,:,None]+d[...,1]*c[:,:,None])<hy+wh[...,0]*ass+wh[...,1]*ac
                blocked|=mask.any(axis=-1)
        # Four body/turret OBB pairs. Impulses and sliding remain approximate.
        close=np.linalg.norm(p[:,1]-p[:,0],axis=-1)<6
        if close.any():
            contact=np.zeros(self.batch,dtype=bool)
            for hx0,hy0,off0 in ((1.5,2.,0.),(.35,.7,-2.)):
                for hx1,hy1,off1 in ((1.5,2.,0.),(.35,.7,-2.)):
                    center0=p[:,0]+np.stack((-s[:,0]*off0,c[:,0]*off0),axis=-1)
                    center1=p[:,1]+np.stack((-s[:,1]*off1,c[:,1]*off1),axis=-1);d=center1-center0;pair=close.copy()
                    for side in (0,1):
                        for u in (np.stack((c[:,side],s[:,side]),axis=-1),np.stack((-s[:,side],c[:,side]),axis=-1)):
                            radius=np.zeros(self.batch)
                            for k,hx,hy in ((0,hx0,hy0),(1,hx1,hy1)):
                                radius+=hx*np.abs(u[:,0]*c[:,k]+u[:,1]*s[:,k])+hy*np.abs(-u[:,0]*s[:,k]+u[:,1]*c[:,k])
                            pair&=np.abs((d*u).sum(axis=-1))<radius-1e-5
                    contact|=pair
            blocked|=contact[:,None]&self.alive[:,::-1]
        return blocked

    @staticmethod
    def _entry(p,delta,lo,hi):
        zero=np.abs(delta)<1e-9;den=np.where(zero,1,delta)
        q=(lo-p)/den;r=(hi-p)/den
        near=np.where(zero,-np.inf,np.minimum(q,r));far=np.where(zero,np.inf,np.maximum(q,r))
        enter=np.maximum(0,near.max(axis=-1));leave=np.minimum(1,far.min(axis=-1))
        valid=(leave>=enter)&~(zero&((p<lo)|(p>hi))).any(axis=-1)
        return np.where(valid,enter,np.inf),near

    def _observed_wall_hit(self, delta, enabled):
        fraction = np.full(self.active.shape, np.inf)
        normal = np.zeros(self.bullets.shape)
        rows, slots = np.nonzero(enabled)
        layouts = self.layout_ids[rows]
        for layout in np.unique(layouts):
            mask = layouts == layout
            idx = rows[mask], slots[mask]
            fraction[idx], normal[idx] = self._projectile_walls[layout].contact(
                self.bullets[idx], delta[idx], STANDARD_RADIUS + WALL_CONTACT_ALLOWANCE)
        return fraction, normal

    def _bullets_step(self,dt):
        remaining=np.full(self.active.shape,dt,dtype=np.float32)
        enabled=self.active&~self.done[:,None]
        observed = self.projectile_mode != 'legacy'
        rounded_hull = self.projectile_mode == ROUNDED_CONTACT_MODE
        for bounce in range(2):
            delta=self.bullet_velocity*remaining[...,None]
            if observed:
                hitwall, normal = self._observed_wall_hit(delta, enabled)
            elif self._native_kernel is not None:
                hitwall,axis=self._native_kernel.nearest_wall(self.bullets,delta,self.walls,padding=.25,
                                                              enabled=enabled,return_axis=True)
            else:
                lo=self.walls[:,None,:,:2]-.25;hi=self.walls[:,None,:,2:]+.25
                entry,near=self._entry(self.bullets[:,:,None,:],delta[:,:,None,:],lo,hi)
                wall=entry.argmin(axis=-1);hitwall=np.take_along_axis(entry,wall[...,None],axis=-1)[...,0]
                wall_near=np.take_along_axis(near,wall[...,None,None],axis=2)[:,:,0,:]
                axis=wall_near.argmax(axis=-1)
            hits=[]
            for side in (0,1):
                a=self.angles[:,side,None];c,s=np.cos(a),np.sin(a);d=self.bullets-self.positions[:,side,None,:]
                local=np.stack((c*d[...,0]+s*d[...,1],-s*d[...,0]+c*d[...,1]),axis=-1)
                ld=np.stack((c*delta[...,0]+s*delta[...,1],-s*delta[...,0]+c*delta[...,1]),axis=-1)
                eligible=self.alive[:,side,None]&((self.owners!=side)|self.deadly)&enabled
                if rounded_hull:
                    hit=np.full(self.active.shape,np.inf)
                    if eligible.any():
                        hit[eligible],_=self._projectile_hull.contact(local[eligible],ld[eligible],
                                                                    STANDARD_RADIUS+WALL_CONTACT_ALLOWANCE,
                                                                    include_overlaps=True)
                else:
                    body,_=self._entry(local,ld,np.array([-1.75,-2.25]),np.array([1.75,2.25]))
                    turret,_=self._entry(local,ld,np.array([-.6,-2.95]),np.array([.6,-1.05]))
                    hit=np.where(eligible,np.minimum(body,turret),np.inf)
                hits.append(hit)
            thit=np.stack(hits,axis=-1);victim=thit.argmin(axis=-1);when=thit.min(axis=-1)
            lethal=np.isfinite(when)&(when<=hitwall)&enabled
            if self.trace_hits:
                for row, shell in zip(*np.nonzero(lethal)):
                    self._hits.append(dict(arena=int(row), shooter=int(self.owners[row,shell]),
                                           victim=int(victim[row,shell]), reflected=bool(self.deadly[row,shell]),
                                           time=float(self.time[row])))
            for side in (0,1):self.alive[:,side]&=~(lethal&(victim==side)).any(axis=-1)
            self.active&=~lethal
            enabled&=~lethal
            collision=np.isfinite(hitwall)&enabled
            fraction=np.where(collision,hitwall,1.)
            self.bullets+=delta*fraction[...,None]*enabled[...,None]
            if observed:
                impact = normal[collision]
                velocity = self.bullet_velocity[collision]
                self.bullet_velocity[collision] = velocity - 2 * (velocity * impact).sum(axis=-1)[:, None] * impact
                self.bullets[collision] += impact * 1e-5
            else:
                for k in (0,1):
                    reflected=collision&(axis==k)
                    self.bullet_velocity[...,k]=np.where(reflected,-self.bullet_velocity[...,k],self.bullet_velocity[...,k])
                    self.bullets[...,k]+=np.where(reflected,np.sign(self.bullet_velocity[...,k])*1e-4,0)
            self.deadly|=collision
            remaining*=np.where(collision,1-fraction,0)
            if not collision.any():break
        lifetime = OBSERVED_LIFETIME if rounded_hull else 10.
        self.age+=dt*enabled;self.active&=self.age<lifetime-1e-9

    def step(self,actions,*,return_observation=True):
        actions=np.asarray(actions,dtype=int)
        if actions.shape!=(self.batch,2) or ((actions<0)|(actions>=18)).any():raise ValueError('actions must be batch x 2 in [0,18)')
        if self.trace_hits:
            self._hits=[]
        was_done=self.done.copy();requests=actions>=9;fire=requests&~self.previous_fire
        for side in (0,1):
            available=~self.active[:,side*5:side*5+5];slot=side*5+available.argmax(axis=-1)
            spawn=fire[:,side]&available.any(axis=-1)&self.alive[:,side]&~was_done
            ids=np.flatnonzero(spawn);j=slot[ids];a=self.angles[ids,side];direction=np.stack((np.sin(a),-np.cos(a)),axis=-1)
            self.bullets[ids,j]=self.positions[ids,side]+2.5*direction;self.bullet_velocity[ids,j]=18*direction
            self.active[ids,j]=True;self.deadly[ids,j]=False;self.age[ids,j]=0
        self.previous_fire=requests if self.trigger_mode=='legacy-edge' else fire
        moves=np.asarray(MOVES,dtype=np.float32)[actions%9];self.angular=moves[...,1]*5
        old=self.positions.copy()
        for sub in range(2):
            da=moves[...,1]*5*(.025 if sub==0 else .005)
            trial=self.angles+da;ok=~self._blocked(self.positions,trial)&self.alive&~was_done[:,None]
            self.angles=np.where(ok,trial,self.angles)
            speed=np.where(moves[...,0]>0,15.95,np.where(moves[...,0]<0,-12.8,0))
            d=np.stack((np.sin(self.angles),-np.cos(self.angles)),axis=-1)*speed[...,None]*.025
            for axis in (0,1):
                trial=self.positions.copy();trial[...,axis]+=d[...,axis]
                ok=~self._blocked(trial,self.angles)&self.alive&~was_done[:,None]
                self.positions[...,axis]=np.where(ok,trial[...,axis],self.positions[...,axis])
            self._bullets_step(.025)
        self.velocity=(self.positions-old)/.05;self.angular.fill(0);self.time+=.05*~was_done
        any_dead=~self.alive.all(axis=-1)
        self.finish=np.where(any_dead&~np.isfinite(self.finish),self.time+3,self.finish)
        both_dead=~self.alive.any(axis=-1);settled=both_dead|(self.time+1e-5>=self.finish)
        self.censored|=(self.time+1e-5>=self.max_seconds)&~any_dead
        self.done|=settled|self.censored
        self.outcome=np.where(settled,self.alive[:,0].astype(int)-self.alive[:,1].astype(int),self.outcome).astype(np.int8)
        newly=self.done&~was_done;reward=np.zeros((self.batch,2),dtype=np.float32)
        reward[:,0]=self.outcome*newly;reward[:,1]=-reward[:,0]
        self.update_goals()
        info=dict(outcome=self.outcome.copy(),censored=self.censored.copy(),newly_done=newly)
        if self.trace_hits:
            info['hits']=self._hits
        observation=self.observe(0) if return_observation else None
        return observation,reward,self.done.copy(),info

    def observe(self,side=0,feature_mode=None):
        n=self.batch;foe=1-side;p=self.positions[:,side];a=self.angles[:,side];c,s=np.cos(a),np.sin(a)
        def ego(d):return np.stack((c*d[...,0]+s*d[...,1],s*d[...,0]-c*d[...,1]),axis=-1)
        present=self.alive[:,foe]
        d=ego(self.positions[:,foe]-p)*present[:,None];v=ego(self.velocity[:,side]);ev=ego(self.velocity[:,foe])*present[:,None];da=np.where(present,self.angles[:,foe]-a,0)
        x=np.zeros((n,FEATURES),dtype=np.float32)
        x[:,:16]=np.column_stack((v/16,self.angular[:,side]/5,d/40,ev/16,np.sin(da),np.cos(da),self.angular[:,foe]*present/5,
            np.linalg.norm(d,axis=-1)/80,self.active[:,side*5:side*5+5].sum(-1)/5,self.active[:,foe*5:foe*5+5].sum(-1)*present/5,present,np.zeros(n),np.zeros(n)))
        x[:,16]=1;x[:,25]=present
        bd=self.bullets-p[:,None,:];dist=np.linalg.norm(bd,axis=-1);order=np.argsort(np.where(self.active,dist,np.inf),axis=-1)[:,:6]
        rows=np.arange(n)[:,None];bd=bd[rows,order];bv=self.bullet_velocity[rows,order]
        br=c[:,None]*bd[...,0]+s[:,None]*bd[...,1];bf=s[:,None]*bd[...,0]-c[:,None]*bd[...,1]
        vr=c[:,None]*bv[...,0]+s[:,None]*bv[...,1];vf=s[:,None]*bv[...,0]-c[:,None]*bv[...,1]
        b=np.stack((br/25,bf/25,vr/18,vf/18,self.deadly[rows,order],self.owners[rows,order]==side,self.age[rows,order]/10),axis=-1)
        b*=self.active[rows,order,None];x[:,34:76]=b.reshape(n,42)
        ray=a[:,None]+np.arange(16)[None,:]*(2*np.pi/16);direction=np.stack((np.sin(ray),-np.cos(ray)),axis=-1)*30
        nearest=None if self._native_kernel is None else self._native_kernel.nearest_wall(p,direction,self.walls)
        # NumPy's SIMD reduction can preserve a different signed zero on a wall boundary.
        if nearest is None or (nearest==0).any():
            entry,_=self._entry(p[:,None,None,:],direction[:,:,None,:],self.walls[:,None,:,:2],self.walls[:,None,:,2:])
            nearest=entry.min(axis=-1)
        x[:,76:92]=np.minimum(1,nearest)
        target=self.nav_goal[:,side]
        if (feature_mode or self.feature_mode)=='direct-opponent':target=np.where(present[:,None],self.positions[:,foe],p)
        gd=ego(target-p)
        x[:,92:94]=gd/40;goal=np.arctan2(target[:,0]-p[:,0],-(target[:,1]-p[:,1]))-a
        x[:,94]=np.sin(goal);x[:,95]=np.cos(goal)
        return np.clip(x,-4,4)

    def rule_actions(self,side=1,style='pursuer'):
        x=self.observe(side,feature_mode='navigation');angle=np.arctan2(x[:,94],x[:,95]);enemy_angle=np.arctan2(x[:,3],x[:,4]);turn=np.where(angle>.1,1,np.where(angle<-.1,-1,0))
        move=np.where(np.abs(angle)<1.1,1,0)
        close=x[:,10]*80<11
        if style=='evader':move=np.where(close,-1,move)
        # Only fire when the enemy lies before the nearest wall along the muzzle ray.
        fire=(np.abs(enemy_angle)<.16)&(x[:,10]*80<x[:,76]*30+1)&(np.floor(self.time/.15).astype(int)%2==0)
        result=np.zeros(self.batch,dtype=int)
        for i,(m,t) in enumerate(MOVES):result[(move==m)&(turn==t)]=i
        return result+fire.astype(int)*9
