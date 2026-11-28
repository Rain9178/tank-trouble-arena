"""Freeze learning rows from actual input logs, with whole-session holdouts."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.neural.features import encode,MOVES,SCHEMA
from tools.official_ai.observation import validate_snapshot
from tools.stream_records import file_identity,iter_records


def build_dataset(sources,out,stride=3,feature_mode='navigation'):
    if feature_mode not in ('navigation','direct-opponent'):raise ValueError('unknown feature mode')
    if Path(out).exists():raise FileExistsError(out)
    x=[];moves=[];fires=[];sessions=[];splits=[];values=[]
    report=dict(schema=SCHEMA,feature_mode=feature_mode,sources=[],stale_excluded=0,partial_lines=0,oversized_lines=0,invalid_excluded=0)
    identities=set();round_sources={}
    for index,source in enumerate(sources):
        source=Path(source);identity=file_identity(source);digest=identity['sha256']
        if digest in identities:continue
        identities.add(digest)
        source_record=dict(path=str(source.resolve()),**identity,source_index=index,rows=0)
        summary=source.with_name('summary.json');outcomes={}
        if summary.exists():
            for r in json.loads(summary.read_text(encoding='utf8')).get('results',{}).get('rounds',[]):
                if r.get('settled'):outcomes[r['id']]={'win':1,'loss':-1,'draw':0}.get(r.get('result'),float('nan'))
        valid_count=0
        for row in iter_records(source,report):
            inp=row.get('input',{});s=row.get('snapshot')
            if inp.get('suppression')=='stale':report['stale_excluded']+=1;continue
            if not validate_snapshot(s,allow_special=True) or 'effective_action' not in inp:
                report['invalid_excluded']+=1;continue
            key=(s['own_id'],s['round_id'])
            if key in round_sources and round_sources[key]!=index:raise ValueError('overlapping session rounds; merge recordings before splitting')
            round_sources[key]=index
            valid_count+=1
            if valid_count%stride:continue
            a=inp['effective_action'];meta=row.get('search',{})
            try:features=encode(s) if feature_mode=='direct-opponent' else encode(s,meta.get('goal'),meta.get('steering'));move=MOVES.index((a['move'],a['turn']))
            except (ValueError,KeyError,TypeError):report['invalid_excluded']+=1;continue
            x.append(features);moves.append(move);fires.append(float(a['fire']));sessions.append(index)
            values.append(outcomes.get(s['round_id'],float('nan')));source_record['rows']+=1
        report['sources'].append(source_record)
    if not x:raise ValueError('no usable actual-input records')
    # At least two distinct sessions are needed; never leak adjacent frames to validation.
    if len(set(sessions))<2:raise ValueError('need at least two complete independent source sessions')
    nonempty=sorted(set(sessions));roles={sid:int(i%4==3) for i,sid in enumerate(nonempty)}
    if not any(roles.values()):roles[nonempty[-1]]=1
    splits=[roles[sid] for sid in sessions]
    for entry in report['sources']:
        entry['split']=('validation' if roles[entry['source_index']] else 'train') if entry['rows'] else 'excluded-empty'
    destination=Path(out);destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as f:
        np.savez_compressed(f,x=np.asarray(x,dtype='float32'),move=np.asarray(moves,dtype='int64'),fire=np.asarray(fires,dtype='float32'),
                            value=np.asarray(values,dtype='float32'),session=np.asarray(sessions,dtype='int32'),split=np.asarray(splits,dtype='int8'),feature_mode=np.array(feature_mode))
    report.update(rows=len(x),train_rows=splits.count(0),validation_rows=splits.count(1),dataset_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('sources',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--stride',type=int,default=3)
    p.add_argument('--feature-mode',choices=('navigation','direct-opponent'),default='navigation')
    a=p.parse_args();print(json.dumps(build_dataset(a.sources,a.out,a.stride,a.feature_mode),ensure_ascii=False))
