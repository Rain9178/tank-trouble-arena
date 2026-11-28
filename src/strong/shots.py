"""Deterministic multi-ricochet angle proposals, checked by moving forecasts."""
import math
from .model import segment_box,hit_tank


def trace_shot(world,side,angle,length=80,max_bounces=6):
    me=world.tanks[side];vx,vy=math.sin(angle),-math.cos(angle)
    x,y=me.x+vx*2.5,me.y+vy*2.5;travel=0.;bounces=0
    while travel<length and bounces<=max_bounces:
        dx,dy=vx*(length-travel),vy*(length-travel);wall_hit=None
        for a,b,c,d in world.walls:
            h=segment_box(x,y,dx,dy,(a-.25,b-.25,c+.25,d+.25))
            if h and (wall_hit is None or h[0]<wall_hit[0]):wall_hit=h
        fraction=wall_hit[0] if wall_hit else 1.
        hits=[]
        for tank in world.tanks:
            if tank.id==me.id and bounces==0:continue
            h=hit_tank(x,y,dx,dy,tank)
            if h is not None and h<=fraction:hits.append((h,tank.id))
        if hits:
            h,victim=min(hits)
            return dict(hit=victim,bounces=bounces,distance=travel+h*(length-travel),angle=angle)
        if wall_hit is None:break
        if wall_hit[1]==(0,0):break
        x+=dx*fraction;y+=dy*fraction;travel+=fraction*(length-travel)
        nx,ny=wall_hit[1];x+=nx*1e-5;y+=ny*1e-5
        if nx:vx=-vx
        if ny:vy=-vy
        bounces+=1
    return dict(hit=None,bounces=bounces,distance=length,angle=angle)


def find_shot_angle(world,side):
    enemy=world.tanks[1-side]
    # A proposal grid, not a hit claim. Moving-opponent checks still decide fire.
    options=[]
    for i in range(96):
        angle=i*math.tau/96
        result=trace_shot(world,side,angle)
        if result['hit']==enemy.id:options.append(result)
    if not options:return None
    best=min(options,key=lambda p:p['distance']+p['bounces']*4)
    return best['angle']
