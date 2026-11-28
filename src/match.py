from dataclasses import asdict
from pathlib import Path
from .arena import Game, MapSpec, Rules
from .bots import act
from .replay import make_header, sha

def play(map_name, seed, bot0, bot1, rules=Rules(), swap=False):
    names=(bot0,bot1)
    if any(n not in ('simple','geometry','escape') for n in names): raise ValueError('unknown controller')
    m=MapSpec.named(map_name); g=Game(m,rules,swap)
    r=make_header(m,rules,swap,seed,[dict(name=n,sha256=sha(Path(__file__).with_name('bots.py')),geometry_sha256=sha(Path(__file__).with_name('botgeom.py'))) for n in names]); r.update(actions=[],hashes=[])
    while not g.result:
        state=g.state()
        obs=dict(tanks=state['tanks'],bullets=state['bullets'],walls=m.walls,width=m.width,height=m.height,tick=g.tick,wall_blocks=[s['wall_blocks'] for s in g.stats])
        actions=[act(n,obs,i) for i,n in enumerate(names)]
        g.step(actions); r['actions'].append([asdict(a) for a in actions]); r['hashes'].append(g.digest())
    r['result']=g.result
    return r
