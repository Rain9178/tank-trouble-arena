"""Frozen action stream and per-tick digest verification."""
from dataclasses import asdict
from pathlib import Path
import hashlib, json
from .arena import Action, Game, MapSpec, Rules

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def make_header(m, r, swap=False, seed=0, bots=None):
    mp=asdict(m); rules=asdict(r)
    return dict(format=1,seed=seed,swap=swap,map=mp,rules=rules,map_sha256=canonical(mp),rules_sha256=canonical(rules),engine_sha256=sha(Path(__file__).with_name('arena.py')),controllers=bots or [])
def record(m, r, actions, swap=False):
    g=Game(m,r,swap); header=make_header(m,r,swap); header.update(actions=[],hashes=[])
    for pair in actions:
        if g.result: break
        g.step(pair); header['actions'].append([asdict(a) for a in pair]); header['hashes'].append(g.digest())
    header['result']=g.result
    return header

def reconstruct(data):
    m=data['map']; m=MapSpec(m['name'],m['width'],m['height'],tuple(tuple(x) for x in m['walls']),tuple(tuple(x) for x in m['spawns']))
    return Game(m,Rules(**data['rules']),data['swap'])

def verify(data):
    if data['format'] != 1 or data['engine_sha256'] != sha(Path(__file__).with_name('arena.py')): raise ValueError('incompatible engine or replay')
    if canonical(data['map'])!=data['map_sha256'] or canonical(data['rules'])!=data['rules_sha256']: raise ValueError('map/rules digest mismatch')
    g=reconstruct(data)
    for idx,pair in enumerate(data['actions']):
        if idx>=len(data['hashes']) or g.result: return idx+1
        g.step([Action(**a) for a in pair])
        if g.digest()!=data['hashes'][idx]: return idx+1
    if len(data['hashes'])!=len(data['actions']) or g.result!=data['result'] or g.result is None: return len(data['actions'])+1
    return None
