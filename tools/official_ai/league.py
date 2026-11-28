"""Sequential, deadline-bounded official local cohorts with frozen candidates.

No scheduler or background restart is installed. A .stop file next to the journal
requests an orderly stop. Development selection and later validation stay separate.
"""
from pathlib import Path
import argparse
from datetime import datetime,timezone
import hashlib
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def select_candidate(reports):
    eligible=[]
    for r in reports:
        x=r['results'];n=x.get('wins',0)+x.get('losses',0)+x.get('draws',0)
        if n:eligible.append(((x.get('wins',0)+.5*x.get('draws',0))/n,n,r))
    if not eligible:raise ValueError('no known completed candidate rounds')
    return max(eligible,key=lambda x:(x[0],x[1]))[2]


def write_journal(path,data):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def verify_models(hashes):
    for name,expected in hashes.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise ValueError(f'frozen model drifted: {name}')


def free_slot():
    import msvcrt
    try:
        with (ROOT/'experiments/official-ai-desktop.lock').open('a+b') as f:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        return True
    except OSError:return False


def run_league(bc,ppo,journal,deadline,blend=.5):
    from tools.fighting_idle import FightingIdle
    from tools.official_ai.evaluate_strong import run
    from tools.official_ai.variants import settings
    journal=Path(journal);journal.parent.mkdir(parents=True,exist_ok=True)
    if journal.exists():raise FileExistsError('choose a new journal; earlier evidence is never overwritten')
    models=[Path(bc).resolve(),Path(ppo).resolve()];hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in models}
    config_path=ROOT/'configs/neural-ai.json';config_hash=hashlib.sha256(config_path.read_bytes()).hexdigest();config=settings()
    auxiliary=config.get('fire_model')
    if config.get('learned_fire') and auxiliary:hashes[str(auxiliary)]=hashlib.sha256(auxiliary.read_bytes()).hexdigest()
    ledger=dict(started=datetime.now(timezone.utc).isoformat(),deadline=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),blend=blend,model_hashes=hashes,cases=[],status='running',selected=None,
                controller_config={k:str(v) if isinstance(v,Path) else v for k,v in config.items()},controller_config_sha256=config_hash)
    write_journal(journal,ledger);stop=journal.with_suffix('.stop');gate=FightingIdle();development=[]
    cases=[dict(id='dev-bc',variant='neural',model=str(models[0]),seconds=600,role='development'),dict(id='dev-ppo',variant='neural',model=str(models[1]),seconds=600,role='development')]
    index=0
    try:
        while time.time()<deadline-90 and not stop.exists():
            if index==len(cases):
                if ledger['selected'] is None:
                    selected=select_candidate(development);ledger['selected']=dict(model=selected['model'],sha256=hashes[selected['model']],basis=f'{len(development)} completed development cohorts; validation begins now, no training updates')
                    for caseid,variant,seconds in [('rule-1','strong',900),('contact-1','contact',900),('neural-1','neural',900),('rule-2','strong',900),('neural-2','neural',900),('contact-2','contact',900),('neural-3','neural',900)]:
                        cases.append(dict(id=caseid,variant=variant,model=selected['model'] if variant=='neural' else None,seconds=seconds,role='validation'))
                else:
                    variant='neural' if (index-len(development))%2 else 'strong'
                    cases.append(dict(id=f'extended-{index}',variant=variant,model=ledger['selected']['model'] if variant=='neural' else None,seconds=900,role='validation'))
            if not gate() or not free_slot():
                ledger['waiting']='fighting activity, unavailable resource check, or occupied tank session';write_journal(journal,ledger);time.sleep(min(20,max(.1,deadline-time.time()-90)));continue
            ledger.pop('waiting',None);case=dict(cases[index]);model=Path(case['model']) if case.get('model') else None
            if hashlib.sha256(config_path.read_bytes()).hexdigest()!=config_hash:raise ValueError('frozen neural controller configuration drifted')
            verify_models(hashes)
            case.update(status='running',started=datetime.now(timezone.utc).isoformat());ledger['cases'].append(case);write_journal(journal,ledger)
            seconds=min(case['seconds'],int(deadline-time.time()-60))
            print(json.dumps(dict(start_case=case['id'],variant=case['variant'],seconds=seconds)),flush=True)
            try:
                with redirect_stdout(io.StringIO()):
                    report=run(seconds=seconds,reflex_mode=True,variant=case['variant'],model_path=model,neural_blend=blend,report_root=journal.parent/'official',deadline=deadline,stop_requested=stop.exists)
                case.update(status='complete' if report['stop_reason']=='fixed_window_complete' else 'partial',path=report['path'],results=report['results'],elapsed=report['elapsed'],stop_reason=report['stop_reason'])
                if case['role']=='development' and case['status']=='complete':development.append(dict(model=str(model),results=report['results']))
                print(json.dumps(dict(finished_case=case['id'],results={k:v for k,v in report['results'].items() if k!='rounds'})),flush=True)
            except Exception as e:
                case.update(status='failed',error=f'{type(e).__name__}: {e}');print(json.dumps(dict(failed_case=case['id'],error=case['error'])),flush=True)
            write_journal(journal,ledger);index+=1
        ledger['status']='stopped' if stop.exists() else 'deadline'
    except Exception as e:
        ledger.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:
        ledger['ended']=datetime.now(timezone.utc).isoformat();write_journal(journal,ledger)
    return ledger


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bc',type=Path,required=True);p.add_argument('--ppo',type=Path,required=True);p.add_argument('--journal',type=Path,required=True);p.add_argument('--deadline',required=True);p.add_argument('--blend',type=float,default=.5)
    a=p.parse_args();end=datetime.fromisoformat(a.deadline.replace('Z','+00:00')).timestamp()
    result=run_league(a.bc,a.ppo,a.journal,end,a.blend);print(json.dumps(dict(status=result['status'],cases=len(result['cases']),selected=result['selected'])),flush=True)
