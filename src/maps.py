"""Conservative grid reachability check for built-in axis-aligned maps."""
from collections import deque
import math
from .arena import Game, Rules

def validate(m):
    g=Game(m,Rules()); radius=g.rules.tank_radius; step=5
    if len(m.spawns)!=2 or any(g.blocked(x,y,radius) for x,y,_ in m.spawns): return False
    if math.dist(m.spawns[0][:2],m.spawns[1][:2])<2*radius: return False
    def cell(p): return (round(p[0]/step),round(p[1]/step))
    start,end=map(cell,m.spawns)
    if any(g.blocked(x*step,y*step,radius) for x,y in (start,end)): return False
    seen={start}; queue=deque([start])
    while queue:
        x,y=queue.popleft()
        if (x,y)==end: return True
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            pt=(x+dx,y+dy)
            if pt not in seen and not g.blocked(pt[0]*step,pt[1]*step,radius): seen.add(pt); queue.append(pt)
    return False
