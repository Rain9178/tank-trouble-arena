"""Stream recorded native forecast teachers into a finite pure neural student."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from src.neural.features import encode,MOVES
from src.neural.joint import make_joint,export_joint,JointNetwork
from tools.official_ai.observation import validate_snapshot
from tools.stream_records import iter_records,file_identity


def extract_row(row,encode_features=True):
    state=row.get('snapshot');sent=row.get('input') or {};meta=row.get('search') or {};forecast=meta.get('physics_oracle') or {}
    if not validate_snapshot(state) or state.get('origin')=='approximate-simulator' or sent.get('suppression')=='stale':return None
    if forecast.get('test_only') is not False or forecast.get('live_unchanged') is not True or forecast.get('round_id')!=state['round_id'] or forecast.get('own_shot_tested'):return None
    action=sent.get('effective_action')
    if not isinstance(action,dict) or type(action.get('fire')) is not bool or any(type(action.get(key)) is not int or action[key] not in (-1,0,1) for key in ('move','turn')):return None
    risk=np.full(18,np.nan,dtype=np.float32);pulses=risk.copy()
    for own_fire,source in ((False,forecast),(True,meta.get('shot_oracle') or {})):
        if source.get('test_only') is not False or source.get('live_unchanged') is not True or source.get('round_id')!=state['round_id'] or bool(source.get('own_shot_tested'))!=own_fire:continue
        for prediction in source.get('predictions',[]):
            pair=(prediction.get('move'),prediction.get('turn'))
            if pair not in MOVES or type(prediction.get('dead')) is not bool:continue
            if own_fire and prediction.get('own_shot_tested') is not True:continue
            duration=prediction.get('turn_seconds') if pair[1] else 0.
            if pair[1] and (type(duration) not in (int,float) or not math.isclose(duration,.03,abs_tol=1e-6)):continue
            index=MOVES.index(pair)+9*own_fire;risk[index]=float(prediction['dead']);pulses[index]=duration
    if not np.isfinite(risk).any():return None
    return dict(x=encode(state) if encode_features else None,action=MOVES.index((action['move'],action['turn']))+9*action['fire'],risk=risk,risk_pulse_seconds=pulses,
                round_id=state['round_id'],own_id=state['own_id'],horizon=meta.get('forecast_horizon'))


def dataset(manifest,out,max_rows=50000,stride=4,resource_check=None,deadline=None):
    manifest=Path(manifest);sources=json.loads(manifest.read_text(encoding='utf8'))['sources'];rows=[];identities=[];session_roles={};seen_hashes=set();last_check=-100
    if not 2<=max_rows<=50000 or stride<1:raise ValueError('invalid bounded dataset size; at most50000 rows')
    usable=[s for s in sources if s.get('split') in ('train','validation')]
    per_source=max(1,max_rows//max(1,len(usable)))
    for source_index,source in enumerate(usable):
        identity=file_identity(source['path'])
        if identity['sha256']!=source['sha256'] or identity['sha256'] in seen_hashes:raise ValueError('source drift or duplicate source')
        seen_hashes.add(identity['sha256']);role=source['split'];counts=dict(usable=0,selected=0)
        for record_index,row in enumerate(iter_records(source['path'])):
            if time.monotonic()-last_check>5:
                last_check=time.monotonic()
                if (deadline is not None and time.time()>=deadline-30) or (resource_check and not resource_check()):raise RuntimeError('dataset resource or deadline stop; no partial dataset promoted')
            state=row.get('snapshot') or {};key=(state.get('own_id'),state.get('round_id'))
            if all(key):
                if key in session_roles and session_roles[key]!=identity['sha256']:raise ValueError('overlapping recorded sessions')
                session_roles[key]=identity['sha256']
            sample=extract_row(row,encode_features=False)
            if sample is None:continue
            counts['usable']+=1
            if counts['usable']%stride or counts['selected']>=per_source or len(rows)>=max_rows:continue
            sample['x']=encode(state)
            sample.update(source_index=source_index,record_index=record_index,record_elapsed=row.get('t',float('nan')))
            rows.append((sample,role));counts['selected']+=1
        identities.append(dict(source,observed=identity,counts=counts))
    if not rows or not any(role=='train' for _,role in rows) or not any(role=='validation' for _,role in rows):raise ValueError('independent nonempty train and validation sessions required')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    temporary=out.with_suffix(out.suffix+'.part')
    with temporary.open('xb') as stream:
        np.savez_compressed(stream,x=np.stack([s['x'] for s,_ in rows]),action=np.array([s['action'] for s,_ in rows]),risk=np.stack([s['risk'] for s,_ in rows]),split=np.array([int(role=='validation') for _,role in rows],dtype=np.int8),
            risk_pulse_seconds=np.stack([s['risk_pulse_seconds'] for s,_ in rows]),own_shot_verified=np.stack([np.isfinite(s['risk'][9:]) for s,_ in rows]),
            source_index=np.array([s['source_index'] for s,_ in rows]),record_index=np.array([s['record_index'] for s,_ in rows]),record_elapsed=np.array([s['record_elapsed'] for s,_ in rows]),
            round_id=np.array([s['round_id'] for s,_ in rows]),own_id=np.array([s['own_id'] for s,_ in rows]),horizon=np.array([s['horizon'] if type(s['horizon']) in (int,float) else float('nan') for s,_ in rows]),sources_json=np.array(json.dumps(identities)))
        stream.flush();os.fsync(stream.fileno())
    with np.load(temporary,allow_pickle=False) as saved:
        if saved['x'].shape!=(len(rows),96) or saved['risk'].shape!=(len(rows),18) or len(saved['source_index'])!=len(rows) or not np.isfinite(saved['x']).all():raise ValueError('dataset integrity check failed')
        for key in saved.files:saved[key]  # Force ZIP checksums before promotion.
    if resource_check and not resource_check():raise RuntimeError('resource stop before dataset promotion; only .part exists')
    temporary.replace(out)
    report=dict(kind='native-forecast-teacher-distillation',sources=identities,rows=len(rows),max_rows=max_rows,stride=stride,
                train_rows=sum(role=='train' for _,role in rows),validation_rows=sum(role=='validation' for _,role in rows),unknown_action_risks='NaN, never safe labels',source_manifest=file_identity(manifest),dataset=file_identity(out),
                row_position='zero-based valid-record ordinal through iter_records, plus elapsed time and round ID; exact source SHA embedded in sources_json',
                risk_labels='nonturn actions or explicitly recorded30ms turn predictions only; old unknown turn durations remain NaN',
                limit='forecasts were captured near the observed input state, not an exact re-execution at every stored pose; only short standard-shell teacher coverage')
    out.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report


def train(data,out,seconds=180,epochs=300,seed=281,deadline=None,resource_check=None,objective='teacher'):
    import torch
    import torch.nn.functional as F
    from tools.distill_objectives import risk_loss
    from tools.train_neural import budget
    torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed);started=time.monotonic();end=budget(seconds,deadline)
    with np.load(data,allow_pickle=False) as arrays:
        x=torch.from_numpy(arrays['x'].copy());actions=torch.from_numpy(arrays['action'].copy()).long();risk=torch.from_numpy(arrays['risk'].copy());split=arrays['split'].copy()
    training=np.flatnonzero(split==0);validation=np.flatnonzero(split==1)
    if not len(training) or not len(validation):raise ValueError('independent train and validation data required')
    model=make_joint();optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    counts=np.bincount(actions[training].numpy(),minlength=18);weight=torch.from_numpy(np.minimum(3,np.sqrt(max(1,counts.max())/np.maximum(counts,1))).astype('float32'))
    def loss(output,ids):
        if objective=='active-v2':
            importance=torch.where(actions[ids]==0,.2,1.)
            policy=(F.cross_entropy(output,actions[ids],weight=weight,reduction='none')*importance).sum()/(weight[actions[ids]]*importance).sum()
        else:policy=F.cross_entropy(output,actions[ids],weight=weight)
        return policy+.35*risk_loss(output,risk[ids],objective)
    best=math.inf;history=[];status='budget_stopped';last_check=-100;identity=file_identity(data)
    for epoch in range(epochs):
        if time.monotonic()>=end:break
        if resource_check and time.monotonic()-last_check>5:
            last_check=time.monotonic()
            if not resource_check():status='resource_busy';break
        model.train()
        for ids in np.array_split(rng.permutation(training),max(1,math.ceil(len(training)/512))):
            optimizer.zero_grad();value=loss(model(x[ids]),ids);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            if time.monotonic()>=end:break
        model.eval()
        with torch.no_grad():
            output=model(x[validation]);validation_loss=float(loss(output,validation));agreement=float((output.argmax(-1)==actions[validation]).float().mean())
            selected=risk[validation].gather(1,output.argmax(-1)[:,None]).flatten();known=torch.isfinite(selected)
            row=dict(epoch=epoch+1,validation_loss=validation_loss,teacher_agreement=agreement,predicted_idle_fraction=float((output.argmax(-1)==0).float().mean()),known_selected_fraction=float(known.float().mean()),known_selected_dead_fraction=float(selected[known].mean()) if known.any() else None)
        history.append(row)
        if validation_loss<best:
            best=validation_loss;export_joint(model,out,dict(stage='native-forecast-distilled-student',objective=objective,seed=seed,epoch=epoch+1,dataset_sha256=identity['sha256'],risk_loss_weight=.35,validation_loss=best))
        if epoch%10==0:print(json.dumps(row),flush=True)
    if not Path(out).exists():raise RuntimeError('stopped before any student checkpoint')
    if len(history)==epochs:status='complete'
    report=dict(stage='native-forecast-distilled-student',objective=objective,status=status,elapsed=time.monotonic()-started,epochs=len(history),train_rows=len(training),validation_rows=len(validation),
                validation_used_for_gradients=False,model=file_identity(out),history=history,official_strength='unmeasured',runtime='direct network argmax; no physics shield or search')
    Path(out).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('dataset','train'));parser.add_argument('--input',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--seconds',type=int,default=180);parser.add_argument('--epochs',type=int,default=300);parser.add_argument('--seed',type=int,default=281);parser.add_argument('--max-rows',type=int,default=50000);parser.add_argument('--stride',type=int,default=4);parser.add_argument('--deadline',required=True)
    parser.add_argument('--objective',choices=('teacher','active-v2'),default='teacher')
    args=parser.parse_args();deadline=datetime.fromisoformat(args.deadline.replace('Z','+00:00')).timestamp()
    if args.out.exists() or args.out.with_suffix('').exists():raise FileExistsError('choose a new output')
    if time.time()>=deadline-30 or args.seconds<=0 or args.epochs<=0:raise ValueError('no bounded work budget')
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.artifacts import freeze_sources
    import msvcrt
    gate=FightingIdle()
    if not gate():raise RuntimeError('fighting, low memory or unavailable resource observation')
    args.out.parent.mkdir(parents=True,exist_ok=True);(ROOT/'experiments').mkdir(exist_ok=True)
    with (ROOT/'experiments/neural-training.lock').open('a+b') as lock,(ROOT/'experiments/official-ai-desktop.lock').open('a+b') as game:
        for stream in (lock,game):stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        archive=args.out.with_suffix('');archive.mkdir();manifest=freeze_sources(archive)
        raw=Path(__file__).read_bytes();relative=str(Path(__file__).relative_to(ROOT));target=archive/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw);manifest[relative]=hashlib.sha256(raw).hexdigest()
        (archive/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        objective_path=ROOT/'tools/distill_objectives.py';objective_relative=str(objective_path.relative_to(ROOT));objective_target=archive/'source'/objective_relative
        objective_target.parent.mkdir(parents=True,exist_ok=True);objective_target.write_bytes(objective_path.read_bytes());manifest[objective_relative]=file_identity(objective_path)['sha256']
        (archive/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        (archive/'input.json').write_text(json.dumps(dict(args={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},input=file_identity(args.input)),indent=2),encoding='utf8')
        result=dataset(args.input,args.out,args.max_rows,args.stride,gate,min(deadline,time.time()+args.seconds+30)) if args.stage=='dataset' else train(args.input,args.out,args.seconds,args.epochs,args.seed,deadline,gate,args.objective)
    print(json.dumps({key:value for key,value in result.items() if key not in ('history','sources')}),flush=True)


if __name__=='__main__':main()
