"""Human versus rule bot, with the same referee and frozen replay."""
import json, math, tkinter as tk
from dataclasses import asdict
from pathlib import Path
from .arena import Action, Game, MapSpec, Rules
from .bots import act
from .replay import make_header, sha

def action_from_keys(keys):
    return Action(int('w' in keys)-int('s' in keys),int('d' in keys)-int('a' in keys),'space' in keys)

def run(map_name, bot, path, rules):
    if bot not in ('simple','geometry','escape'): raise ValueError('unknown controller')
    path=Path(path)
    if path.exists(): raise ValueError('output exists')
    m=MapSpec.named(map_name); g=Game(m,rules); keys=set()
    data=make_header(m,rules,False,0,[dict(name='human'),dict(name=bot,sha256=sha(Path(__file__).with_name('bots.py')),geometry_sha256=sha(Path(__file__).with_name('botgeom.py')))])
    data.update(actions=[],hashes=[])
    root=tk.Tk(); root.title('Tank Arena — play'); c=tk.Canvas(root,width=m.width,height=m.height+32,bg='#f7f3e8'); c.pack()
    root.bind('<KeyPress>',lambda e:keys.add(e.keysym.lower())); root.bind('<KeyRelease>',lambda e:keys.discard(e.keysym.lower()))
    root.bind('<FocusOut>',lambda e:keys.clear())
    saved=False
    def frame():
        nonlocal saved
        if not g.result:
            s=g.state(); obs=dict(tanks=s['tanks'],bullets=s['bullets'],walls=m.walls,width=m.width,height=m.height,tick=g.tick,wall_blocks=[v['wall_blocks'] for v in g.stats])
            actions=[action_from_keys(keys),act(bot,obs,1)]
            g.step(actions); data['actions'].append([asdict(a) for a in actions]); data['hashes'].append(g.digest())
        if g.result and not saved:
            data['result']=g.result; path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('x',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,separators=(',',':'))
            saved=True
        c.delete('all')
        for x1,y1,x2,y2 in m.walls: c.create_rectangle(x1,y1,x2,y2,fill='#30343b',outline='')
        for i,t in enumerate(g.tanks):
            r=g.rules.tank_radius; color=('#dc4b4b','#386cbd')[i]
            c.create_oval(t.x-r,t.y-r,t.x+r,t.y+r,fill=color,outline='black')
            c.create_line(t.x,t.y,t.x+18*math.cos(t.angle),t.y+18*math.sin(t.angle),fill=color,width=4)
        for b in g.bullets: c.create_oval(b.x-3,b.y-3,b.x+3,b.y+3,fill='black')
        c.create_text(8,m.height+16,anchor='w',text=f'WASD move/turn, Space fire | {g.result or "playing"}')
        root.after(17,frame)
    frame(); root.mainloop()
