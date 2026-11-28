import argparse, json, sys
from pathlib import Path
from .arena import Rules
from .match import play
from .replay import verify

def main():
    p=argparse.ArgumentParser(description='Tank Arena prototype')
    sub=p.add_subparsers(dest='cmd',required=True)
    m=sub.add_parser('match'); m.add_argument('--map',choices=['open','crossroads','corridor'],default='open'); m.add_argument('--seed',type=int,default=1); m.add_argument('--a',default='simple'); m.add_argument('--b',default='geometry'); m.add_argument('--ticks',type=int,default=1800); m.add_argument('--swap',action='store_true'); m.add_argument('--out',required=True)
    h=sub.add_parser('play'); h.add_argument('--map',choices=['open','crossroads','corridor'],default='open'); h.add_argument('--bot',default='geometry'); h.add_argument('--out',required=True)
    for name in ('verify','watch'):
        q=sub.add_parser(name); q.add_argument('file')
    a=p.parse_args()
    if a.cmd=='match':
        if not 1<=a.ticks<=18000: p.error('ticks must be 1..18000')
        path=Path(a.out)
        if path.exists(): p.error('output exists; choose another name')
        data=play(a.map,a.seed,a.a,a.b,Rules(timeout=a.ticks),a.swap)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False,separators=(',',':'))
        print(f"result={data['result']} ticks={len(data['actions'])} replay={path}")
    elif a.cmd=='play':
        from .human import run
        run(a.map,a.bot,a.out,Rules())
    else:
        data=json.loads(Path(a.file).read_text(encoding='utf-8'))
        mismatch=verify(data)
        if mismatch is not None: print(f'divergence at tick {mismatch}',file=sys.stderr); return 1
        print(f'verified {len(data["actions"])} ticks, result={data["result"]}')
        if a.cmd=='watch':
            from .viewer import show
            show(data)
    return 0
if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,KeyError,TypeError,OSError) as e:
        print(f'error: {e}',file=sys.stderr); sys.exit(2)
