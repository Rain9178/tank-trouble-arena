"""Generate fresh rectangular mazes from measured development topology."""

from itertools import groupby

import numpy as np


def _panels(cols, rows, openings):
    width,height=10*cols,10*rows
    walls=[(-.4,-.4,width+.4,.4),(-.4,height-.4,width+.4,height+.4),
           (-.4,-.4,.4,height+.4),(width-.4,-.4,width+.4,height+.4)]

    def closed_runs(length,is_open):
        for opened,indices in groupby(range(length),key=is_open):
            if not opened:
                run=list(indices)
                yield run[0],run[-1]+1

    for x in range(1,cols):
        for start,end in closed_runs(rows,lambda y: ((x-1,y),(x,y)) in openings):
            walls.append((10*x-.4,10*start-.4,10*x+.4,10*end+.4))
    for y in range(1,rows):
        for start,end in closed_runs(cols,lambda x: ((x,y-1),(x,y)) in openings):
            walls.append((10*start-.4,10*y-.4,10*end+.4,10*y+.4))
    return walls


def _connected_edges(cols,rows,edge_count,target_dead_ends,rng):
    cells=[(x,y) for x in range(cols) for y in range(rows)]
    all_edges=[(p,q) for p in cells for q in ((p[0]+1,p[1]),(p[0],p[1]+1))
               if q[0]<cols and q[1]<rows]
    best=None
    for _ in range(12):
        parents={cell:cell for cell in cells}
        degree=dict.fromkeys(cells,0)
        opened=[]
        remaining=[]

        def component(cell):
            while parents[cell]!=cell:
                parents[cell]=parents[parents[cell]]
                cell=parents[cell]
            return cell

        for index in rng.permutation(len(all_edges)):
            a,b=all_edges[index]
            left,right=component(a),component(b)
            if left==right:
                remaining.append((a,b))
                continue
            parents[left]=right
            opened.append((a,b))
        opened.extend(remaining[:edge_count-len(opened)])
        for a,b in opened:
            degree[a]+=1
            degree[b]+=1
        distance=abs(sum(value==1 for value in degree.values())-target_dead_ends)
        if best is None or distance<best[0]:
            best=distance,opened
        if distance==0:
            break
    return set(best[1])


def calibrated_layouts(profile,seed,amount):
    if not profile or not 1<=amount<=128:
        raise ValueError('A bounded, measured maze profile is required.')
    sizes=[]
    for row in profile:
        cols,rows,count,edges,ends=[row[key] for key in ('cols','rows','count','open_edges','dead_ends')]
        nodes=cols*rows
        if (not 2<=cols<=8 or not 2<=rows<=6 or count<1 or not nodes-1<=edges<=2*nodes-cols-rows
                or not 0<=ends<=nodes):
            raise ValueError('Maze profile dimensions, counts or graph statistics are invalid.')
        sizes.append((int(cols),int(rows),int(count),int(round(edges)),int(round(ends))))
    rng=np.random.default_rng(seed)
    cumulative=np.cumsum([case[2] for case in sizes],dtype=np.float64)
    selected=np.searchsorted(cumulative,(np.arange(amount)+rng.random())*cumulative[-1]/amount,side='right')
    rng.shuffle(selected)
    layouts=[]
    for index in selected:
        cols,rows,_,edges,ends=sizes[index]
        opened=_connected_edges(cols,rows,edges,ends,rng)
        layouts.append(_panels(cols,rows,opened))
    return layouts
