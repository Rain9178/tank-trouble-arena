"""Visibility graph over inflated rectangular walls for simple wall avoidance."""
import heapq, math

def line_clear(a,b,walls):
    dx=b[0]-a[0]; dy=b[1]-a[1]
    for x1,y1,x2,y2 in walls:
        lo,hi=0.0,1.0
        for p,q in ((-dx,a[0]-x1),(dx,x2-a[0]),(-dy,a[1]-y1),(dy,y2-a[1])):
            if p==0:
                if q<0: break
            else:
                t=q/p
                if p<0: lo=max(lo,t)
                else: hi=min(hi,t)
                if lo>hi: break
        else: return False
    return True

def waypoint(start,goal,walls,width,height,radius=11):
    padded=[(x1-radius,y1-radius,x2+radius,y2+radius) for x1,y1,x2,y2 in walls]
    if line_clear(start,goal,padded): return goal
    points=[start,goal]
    for x1,y1,x2,y2 in padded:
        for x,y in ((x1-1,y1-1),(x1-1,y2+1),(x2+1,y1-1),(x2+1,y2+1)):
            if radius<=x<=width-radius and radius<=y<=height-radius and all(not (a<=x<=c and b<=y<=d) for a,b,c,d in padded): points.append((x,y))
    costs={0:0}; previous={}; heap=[(0,0)]
    while heap:
        cost,i=heapq.heappop(heap)
        if cost!=costs[i]: continue
        if i==1: break
        for j in range(1,len(points)):
            if j==i or not line_clear(points[i],points[j],padded): continue
            new=cost+math.dist(points[i],points[j])
            if new<costs.get(j,float('inf')):
                costs[j]=new; previous[j]=i; heapq.heappush(heap,(new,j))
    if 1 not in previous: return None
    i=1
    while previous[i]!=0: i=previous[i]
    return points[i]

def bank_angle(start,goal,walls,radius=2):
    """Shortest unobstructed one-wall reflection, or None; no future state used."""
    candidates=[]
    padded=[(a-radius,b-radius,c+radius,d+radius) for a,b,c,d in walls]
    for i,(x1,y1,x2,y2) in enumerate(padded):
        for axis,plane,low,high,side in ((0,x1,y1,y2,-1),(0,x2,y1,y2,1),(1,y1,x1,x2,-1),(1,y2,x1,x2,1)):
            if side*(start[axis]-plane)<=0 or side*(goal[axis]-plane)<=0: continue
            mirror=list(goal); mirror[axis]=2*plane-goal[axis]
            delta=mirror[axis]-start[axis]
            if delta==0: continue
            t=(plane-start[axis])/delta
            if not 0<t<1: continue
            other=1-axis; crossing=start[other]+t*(mirror[other]-start[other])
            if not low+1<crossing<high-1: continue
            point=[0.0,0.0]; point[axis]=plane; point[other]=crossing
            others=padded[:i]+padded[i+1:]
            if not line_clear(start,point,others) or not line_clear(point,goal,others): continue
            dist=math.dist(start,point)+math.dist(point,goal)
            candidates.append((dist,math.atan2(point[1]-start[1],point[0]-start[0])))
    return min(candidates)[1] if candidates else None
