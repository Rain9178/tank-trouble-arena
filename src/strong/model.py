"""Official-scale polygon/swept forecast, not a replacement for Box2D adjudication.

Free motion and muzzle constants follow the pinned public source. Contact sliding,
angular impulses and rounded polygon corners are approximations; conformance is
measured separately. Coordinates are metres, seconds, rotation zero points up.
"""
from dataclasses import dataclass, field
import math

FORWARD, BACK, TURN, BULLET_SPEED = 15.95, 12.8, 5.0, 18.0
BODY = ((-1.5,-2),(1.5,-2),(1.5,2),(-1.5,2))
TURRET = ((-.35,-2.7),(.35,-2.7),(.35,-1.3),(-.35,-1.3))


@dataclass
class Tank:
    id: str
    x: float
    y: float
    angle: float
    vx: float = 0
    vy: float = 0
    angular: float = 0
    shapes: tuple = (BODY,TURRET)
    locked: bool = False
    weapon: int = -1


@dataclass
class Projectile:
    owner: str
    x: float
    y: float
    vx: float
    vy: float
    deadly: bool = False
    age: float = 0
    radius: float = .25


def transform(tank, polygon):
    c,s=math.cos(tank.angle),math.sin(tank.angle)
    return [(tank.x+c*x-s*y,tank.y+s*x+c*y) for x,y in polygon]


def tank_shapes(tank):
    return [transform(tank,p) for p in tank.shapes]


def overlap(a,b):
    for p in (a,b):
        for i in range(len(p)):
            q,r=p[i],p[(i+1)%len(p)];nx,ny=q[1]-r[1],r[0]-q[0]
            aa=[x*nx+y*ny for x,y in a];bb=[x*nx+y*ny for x,y in b]
            if max(aa)<=min(bb)+1e-8 or max(bb)<=min(aa)+1e-8:return False
    return True


def rectangle(r):
    a,b,c,d=r;return ((a,b),(c,b),(c,d),(a,d))


def segment_box(x,y,dx,dy,box):
    """Entry fraction and surface normal for a swept point versus rectangle."""
    lo,hi=0.0,1.0;normal=(0,0)
    for pos,delta,left,right,n in ((x,dx,box[0],box[2],(1,0)),(y,dy,box[1],box[3],(0,1))):
        if abs(delta)<1e-12:
            if pos<left or pos>right:return None
            continue
        t1,t2=(left-pos)/delta,(right-pos)/delta
        near,far=min(t1,t2),max(t1,t2)
        if near>lo:lo=near;normal=(-n[0],-n[1]) if delta>0 else n
        hi=min(hi,far)
        if lo>hi:return None
    if hi<0 or lo>1:return None
    return max(0,lo),normal


def hit_tank(x,y,dx,dy,tank,radius=.25):
    c,s=math.cos(tank.angle),math.sin(tank.angle)
    px,py=x-tank.x,y-tank.y
    lx,ly=c*px+s*py,-s*px+c*py
    vx,vy=c*dx+s*dy,-s*dx+c*dy
    hits=[]
    for p in tank.shapes:
        xs,ys=zip(*p)
        h=segment_box(lx,ly,vx,vy,(min(xs)-radius,min(ys)-radius,max(xs)+radius,max(ys)+radius))
        if h:hits.append(h[0])
    return min(hits) if hits else None


@dataclass
class World:
    tanks: list
    walls: list
    projectiles: list
    dead: set = field(default_factory=set)
    round_id: str = ''
    now: float = 0

    @classmethod
    def from_snapshot(cls,s):
        tanks=[Tank(t['id'],t['x'],t['y'],t['angle'],t.get('vx',0),t.get('vy',0),
                    t.get('angular',0),tuple(tuple(tuple(v) for v in p) for p in t.get('shapes',(BODY,TURRET))),t.get('locked',False),t.get('weapon',-1)) for t in s['tanks']]
        walls=[]
        for p in s['walls']:
            xs,ys=zip(*p);walls.append((min(xs),min(ys),max(xs),max(ys)))
        bullets=[Projectile(p['owner'],p['x'],p['y'],p['vx'],p['vy'],p.get('deadly',False),p.get('age',0),p.get('radius',.25)) for p in s['projectiles']]
        return cls(tanks,walls,bullets,round_id=s.get('round_id',''),now=s.get('now',0))

    def copy(self):
        return World([Tank(**vars(t)) for t in self.tanks],self.walls,
                     [Projectile(**vars(p)) for p in self.projectiles],set(self.dead),self.round_id,self.now)

    def blocked(self,tank,other=None):
        shapes=tank_shapes(tank)
        bounds=[(min(x for x,y in p),min(y for x,y in p),max(x for x,y in p),max(y for x,y in p)) for p in shapes]
        for w in self.walls:
            for p,b in zip(shapes,bounds):
                if b[2]<=w[0] or b[0]>=w[2] or b[3]<=w[1] or b[1]>=w[3]:continue
                if overlap(p,rectangle(w)):return True
        if other is not None and math.hypot(tank.x-other.x,tank.y-other.y)>6:return False
        return other is not None and any(overlap(p,q) for p in shapes for q in tank_shapes(other))

    def move_tank(self,index,action,dt):
        t=self.tanks[index]
        if t.locked or t.id in self.dead:return
        if not action.move and not action.turn:
            t.vx=t.vy=t.angular=0;return
        other=self.tanks[1-index] if len(self.tanks)==2 and self.tanks[1-index].id not in self.dead else None
        old=t.angle;t.angle+=TURN*action.turn*dt
        if action.turn and self.blocked(t,other):t.angle=old
        speed=FORWARD if action.move>0 else -BACK if action.move<0 else 0
        vx,vy=math.sin(t.angle)*speed,-math.cos(t.angle)*speed
        x,y=t.x,t.y
        t.x+=vx*dt
        if vx and self.blocked(t,other):t.x=x
        t.y+=vy*dt
        if vy and self.blocked(t,other):t.y=y
        t.vx,t.vy=(t.x-x)/dt,(t.y-y)/dt;t.angular=TURN*action.turn

    def shoot(self,side):
        t=self.tanks[side]
        if t.locked or t.id in self.dead or sum(p.owner==t.id for p in self.projectiles)>=5:return None
        sx,sy=math.sin(t.angle),-math.cos(t.angle)
        p=Projectile(t.id,t.x+sx*2.5,t.y+sy*2.5,sx*18,sy*18)
        self.projectiles.append(p);return p

    def advance_projectile(self,p,dt):
        remaining=dt
        for _ in range(8):
            dx,dy=p.vx*remaining,p.vy*remaining
            impact=None
            for w in self.walls:
                r=p.radius;h=segment_box(p.x,p.y,dx,dy,(w[0]-r,w[1]-r,w[2]+r,w[3]+r))
                if h and (impact is None or h[0]<impact[0]):impact=h
            fraction=impact[0] if impact else 1
            lethal=[]
            for t in self.tanks:
                if t.id in self.dead or (t.id==p.owner and not p.deadly):continue
                hit=hit_tank(p.x,p.y,dx,dy,t,p.radius)
                if hit is not None and hit<=fraction:lethal.append((hit,t.id))
            if lethal:
                hit,victim=min(lethal);self.dead.add(victim)
                p.x+=dx*hit;p.y+=dy*hit
                return False
            p.x+=dx*fraction;p.y+=dy*fraction
            if impact is None:break
            p.deadly=True;nx,ny=impact[1]
            if nx==ny==0:return False  # malformed/spawn-inside-wall shot: stop safely
            if nx:p.vx=-p.vx
            if ny:p.vy=-p.vy
            p.x+=nx*1e-5;p.y+=ny*1e-5
            remaining*=1-fraction
            if remaining<1e-7:break
        p.age+=dt
        return p.age<10

    def step(self,actions,dt=.05):
        # Substeps reduce moving-body crossing error. Bullet/wall traversal is swept.
        count=max(1,math.ceil(dt/.025));delta=dt/count
        for i,a in enumerate(actions):
            if a.fire:self.shoot(i)
        for _ in range(count):
            for i,a in enumerate(actions):self.move_tank(i,a,delta)
            self.projectiles=[p for p in self.projectiles if self.advance_projectile(p,delta)]
            self.now+=delta
