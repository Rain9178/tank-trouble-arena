"""Versioned egocentric features shared by recorded, simulated and live states."""
import math
import numpy as np

SCHEMA='tank-ego-v1-96'
FEATURES=96
MOVES=((0,0),(0,-1),(0,1),(1,0),(1,-1),(1,1),(-1,0),(-1,-1),(-1,1))


def weapon_index(w):return w+1 if isinstance(w,int) and -1<=w<=6 else 8


def encode(s,goal=None,steering=None):
    me=next(t for t in s['tanks'] if t['id']==s['own_id'])
    foe=next((t for t in s['tanks'] if t['id']!=s['own_id']),None)
    a=me['angle'];c,si=math.cos(a),math.sin(a)
    def ego(x,y):return c*x+si*y,si*x-c*y
    v=ego(me.get('vx',0),me.get('vy',0));d=ego(foe['x']-me['x'],foe['y']-me['y']) if foe else (0,0)
    ev=ego(foe.get('vx',0),foe.get('vy',0)) if foe else (0,0)
    delta=foe['angle']-a if foe else 0
    ammo=lambda t:sum(p['owner']==t['id'] for p in s.get('projectiles',[])) if t else 0
    values=[v[0]/16,v[1]/16,me.get('angular',0)/5,d[0]/40,d[1]/40,ev[0]/16,ev[1]/16,
            math.sin(delta),math.cos(delta),foe.get('angular',0)/5 if foe else 0,math.hypot(*d)/80,
            ammo(me)/5,ammo(foe)/5,float(foe is not None),float(me.get('locked',False)),float(bool(s.get('upgrades')))]
    for t in (me,foe):values.extend(float(i==weapon_index(t.get('weapon')) if t else False) for i in range(9))
    bullets=sorted(s.get('projectiles',[]),key=lambda p:(math.hypot(p['x']-me['x'],p['y']-me['y']),p.get('owner','')))
    for i in range(6):
        if i>=len(bullets):values.extend([0.]*7);continue
        p=bullets[i];r,f=ego(p['x']-me['x'],p['y']-me['y']);vr,vf=ego(p['vx'],p['vy'])
        values.extend([r/25,f/25,vr/18,vf/18,float(p.get('deadly',False)),float(p['owner']==me['id']),p.get('age',0)/10])
    boxes=[]
    for p in s.get('walls',[]):
        xs,ys=zip(*p);boxes.append((min(xs),min(ys),max(xs),max(ys)))
    # Slab intersection, including a zero-length ray when already inside a wall.
    for i in range(16):
        ray=a+2*math.pi*i/16;dx,dy=math.sin(ray),-math.cos(ray);nearest=30.
        for box in boxes:
            lo,hi=0.,30.
            for pos,vel,left,right in ((me['x'],dx,box[0],box[2]),(me['y'],dy,box[1],box[3])):
                if abs(vel)<1e-9:
                    if not left<=pos<=right:hi=-1;break
                else:
                    q,r=(left-pos)/vel,(right-pos)/vel;lo=max(lo,min(q,r));hi=min(hi,max(q,r))
            if hi>=lo:nearest=min(nearest,lo)
        values.append(nearest/30)
    if goal is None:goal=(foe['x'],foe['y']) if foe else (me['x'],me['y'])
    gr,gf=ego(goal[0]-me['x'],goal[1]-me['y'])
    if steering is None:steering=math.atan2(goal[0]-me['x'],-(goal[1]-me['y']))
    values.extend([gr/40,gf/40,math.sin(steering-a),math.cos(steering-a)])
    result=np.clip(np.asarray(values,dtype=np.float32),-4,4)
    if result.shape!=(FEATURES,) or not np.isfinite(result).all():raise ValueError('non-finite or invalid feature state')
    return result
