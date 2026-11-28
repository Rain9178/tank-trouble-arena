"""Deterministic fixed-tick offline referee. See docs/RULES.md."""
from dataclasses import dataclass, asdict
import hashlib, json, math

@dataclass(frozen=True)
class Rules:
    timeout: int = 1800
    tank_radius: float = 11.0
    bullet_radius: float = 2.0
    speed: float = 2.0
    turn: float = 0.055
    bullet_speed: float = 6.0
    bullet_life: int = 240
    bounce_limit: int = 8
    cooldown: int = 30
    max_bullets: int = 5

@dataclass(frozen=True)
class Action:
    move: int = 0
    turn: int = 0
    fire: bool = False
    def __post_init__(self):
        if self.move not in (-1, 0, 1) or self.turn not in (-1, 0, 1) or type(self.fire) is not bool:
            raise ValueError('invalid action')

@dataclass(frozen=True)
class MapSpec:
    name: str
    width: int
    height: int
    walls: tuple
    spawns: tuple
    @staticmethod
    def open():
        return MapSpec('open', 400, 300, (), ((60, 150, 0), (340, 150, math.pi)))
    @staticmethod
    def named(name):
        maps = {
            'open': MapSpec.open(),
            'crossroads': MapSpec('crossroads',400,300,((150,0,160,105),(150,195,160,300),(240,0,250,105),(240,195,250,300)),((60,150,0),(340,150,math.pi))),
            'corridor': MapSpec('corridor',400,300,((100,0,110,190),(200,110,210,300),(300,0,310,190)),((55,60,0),(355,240,math.pi)))
        }
        if name not in maps: raise ValueError('unknown map')
        return maps[name]

@dataclass
class Tank:
    x: float
    y: float
    angle: float
    cooldown: int = 0

@dataclass
class Bullet:
    x: float
    y: float
    vx: float
    vy: float
    owner: int
    life: int
    bounces: int = 0
    age: int = 0


def overlaps(x,y,r,rect):
    x1,y1,x2,y2=rect
    cx=max(x1,min(x,x2)); cy=max(y1,min(y,y2))
    return (x-cx)**2+(y-cy)**2 < r*r

class Game:
    def __init__(self, map_spec, rules=Rules(), swap=False):
        self.map=map_spec; self.rules=rules
        spawns=map_spec.spawns[::-1] if swap else map_spec.spawns
        self.tanks=[Tank(*p) for p in spawns]
        self.bullets=[]; self.tick=0; self.result=None
        self.stats=[dict(shots=0,hits=0,self_hits=0,wall_blocks=0) for _ in range(2)]
    def blocked(self,x,y,r):
        return x-r < 0 or y-r < 0 or x+r > self.map.width or y+r > self.map.height or any(overlaps(x,y,r,w) for w in self.map.walls)
    def step(self, actions):
        if self.result: raise ValueError('game already finished')
        if len(actions)!=2 or not all(isinstance(a,Action) for a in actions): raise ValueError('two actions required')
        r=self.rules
        old=[(t.x,t.y) for t in self.tanks]
        proposed=[]
        for i,(t,a) in enumerate(zip(self.tanks,actions)):
            t.angle=(t.angle+a.turn*r.turn)%(2*math.pi)
            x=t.x+math.cos(t.angle)*a.move*r.speed; y=t.y+math.sin(t.angle)*a.move*r.speed
            if self.blocked(x,y,r.tank_radius):
                x,y=t.x,t.y; self.stats[i]['wall_blocks']+=int(a.move!=0)
            proposed.append((x,y))
        if math.dist(*proposed)<2*r.tank_radius:
            proposed=old
        for i,(t,a) in enumerate(zip(self.tanks,actions)):
            t.x,t.y=proposed[i]; t.cooldown=max(0,t.cooldown-1)
            if a.fire and t.cooldown==0 and sum(b.owner==i for b in self.bullets)<r.max_bullets:
                dx,dy=math.cos(t.angle),math.sin(t.angle)
                # Spawn inside tank, owner protected for first five ticks.
                self.bullets.append(Bullet(t.x,t.y,dx*r.bullet_speed,dy*r.bullet_speed,i,r.bullet_life))
                t.cooldown=r.cooldown; self.stats[i]['shots']+=1
        hit=set(); survivors=[]
        for b in self.bullets:
            b.age+=1; b.life-=1; killed=False
            # Axis-separated small steps; x resolves before y at a corner.
            n=max(1,math.ceil(max(abs(b.vx),abs(b.vy))/r.bullet_radius))
            for _ in range(n):
                nx=b.x+b.vx/n
                if self.blocked(nx,b.y,r.bullet_radius): b.vx=-b.vx; b.bounces+=1
                else: b.x=nx
                ny=b.y+b.vy/n
                if self.blocked(b.x,ny,r.bullet_radius): b.vy=-b.vy; b.bounces+=1
                else: b.y=ny
                for j,t in enumerate(self.tanks):
                    if j==b.owner and b.age<=5: continue
                    if math.hypot(b.x-t.x,b.y-t.y) <= r.tank_radius+r.bullet_radius:
                        hit.add(j); self.stats[b.owner]['hits']+=1
                        if j==b.owner: self.stats[j]['self_hits']+=1
                        killed=True; break
                if killed or b.bounces>r.bounce_limit: break
            if not killed and b.life>0 and b.bounces<=r.bounce_limit: survivors.append(b)
        self.bullets=survivors; self.tick+=1
        if len(hit)==2: self.result='draw'
        elif hit: self.result='p'+str(1-next(iter(hit)))
        elif self.tick>=r.timeout: self.result='timeout'
        return self.result
    def state(self):
        return dict(tick=self.tick,tanks=[asdict(t) for t in self.tanks],bullets=[asdict(b) for b in self.bullets],result=self.result,stats=self.stats)
    def digest(self):
        return hashlib.sha256(json.dumps(self.state(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
