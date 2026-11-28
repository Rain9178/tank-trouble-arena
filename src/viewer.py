"""Read-only replay viewer: referee consumes recorded actions, no bot calls."""
import tkinter as tk
import math
from .arena import Action
from .replay import reconstruct, verify

def show(data):
    mismatch=verify(data)
    if mismatch is not None: raise ValueError(f'replay diverges at tick {mismatch}')
    g=reconstruct(data); root=tk.Tk(); root.title('Tank Arena — replay')
    canvas=tk.Canvas(root,width=g.map.width,height=g.map.height+32,bg='#f7f3e8'); canvas.pack()
    index=0; paused=False
    def toggle(event):
        nonlocal paused
        paused=not paused
    root.bind('<space>',toggle)
    def frame():
        nonlocal index
        if not paused and index<len(data['actions']):
            g.step([Action(**a) for a in data['actions'][index]]); index+=1
        canvas.delete('all')
        for x1,y1,x2,y2 in g.map.walls: canvas.create_rectangle(x1,y1,x2,y2,fill='#30343b',outline='')
        for i,t in enumerate(g.tanks):
            r=g.rules.tank_radius; c=('#dc4b4b','#386cbd')[i]
            canvas.create_oval(t.x-r,t.y-r,t.x+r,t.y+r,fill=c,outline='black')
            canvas.create_line(t.x,t.y,t.x+18*math.cos(t.angle),t.y+18*math.sin(t.angle),fill=c,width=4)
        for b in g.bullets: canvas.create_oval(b.x-3,b.y-3,b.x+3,b.y+3,fill='black')
        canvas.create_text(8,g.map.height+16,anchor='w',text=f'tick {index}/{len(data["actions"])}  result: {g.result or "running"}  | Space: pause')
        root.after(17,frame)
    frame(); root.mainloop()
