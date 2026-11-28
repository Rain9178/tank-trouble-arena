"""Stream actual official logs into timing, activity and controller diagnostics."""
from pathlib import Path
from collections import Counter
import argparse
import json
import math
import sys
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.stream_records import file_identity,iter_records
from tools.official_ai.results import RoundLedger
from tools.official_ai.observation import validate_snapshot,VERSION


def analyze(path):
    path=Path(path);path=path/'observations.jsonl' if path.is_dir() else path
    stats=dict(partial_lines=0);ledger=RoundLedger();counts=Counter();modes=Counter();models=set();controllers=set();last_t=0;official=True;observed=0
    for row in iter_records(path,stats):
        counts['rows']+=1;last_t=row.get('t',last_t);state=row.get('snapshot');ledger.feed(state)
        if state:
            observed+=1
            if state.get('origin')=='approximate-simulator' or state.get('version')!=VERSION or state.get('mode')!='client local':official=False
        metadata=row.get('search',{});modes[metadata.get('mode',metadata.get('pipeline','waiting'))]+=1
        if metadata.get('controller_version'):controllers.add(metadata['controller_version'])
        for info in (metadata.get('neural',{}),metadata):
            if info.get('model_sha256'):models.add(info['model_sha256'])
        if row.get('input',{}).get('suppression')=='stale':counts['stale_input_frames']+=1
        if not validate_snapshot(state,allow_special=True) or len(state['tanks'])!=2:continue
        counts['combat_frames']+=1
        own=next(t for t in state['tanks'] if t['id']==state['own_id'])
        action=row.get('input',{}).get('effective_action') or row.get('action',{})
        stationary=math.hypot(own.get('vx',0),own.get('vy',0))<.25 and abs(own.get('angular',0))<.2
        if stationary:counts['stationary_frames']+=1
        if action.get('fire'):
            counts['actual_fire_frames']+=1
            if stationary:counts['stationary_fire_frames']+=1
            if metadata.get('network_fire',{}).get('approved'):counts['actual_network_pressure_shots']+=1
            if metadata.get('variant')=='contact' and not metadata.get('contact_fire',{}).get('approved'):counts['contact_unapproved_fire_frames']+=1
        if stationary and not action.get('move') and not action.get('turn') and not action.get('fire'):counts['passive_idle_frames']+=1
        if metadata.get('neural',{}).get('active'):counts['neural_active_frames']+=1
        if metadata.get('neural',{}).get('changed_rule_action'):counts['neural_changed_rule_frames']+=1
        if metadata.get('contact_fire',{}).get('approved'):counts['contact_approved_frames']+=1
    for key in ('combat_frames','actual_fire_frames','contact_unapproved_fire_frames','stationary_frames','passive_idle_frames','stationary_fire_frames','neural_active_frames','neural_changed_rule_frames','actual_network_pressure_shots','contact_approved_frames','stale_input_frames'):counts[key]+=0
    result=dict(source=dict(path=str(path.resolve()),**file_identity(path)),**stats,**dict(counts),last_observation_elapsed=last_t,
                modes=dict(modes),models=sorted(models),controller_versions=sorted(controllers),results=ledger.report(),official_local_source=bool(official and observed),
                stationary_observation_fraction=counts['stationary_frames']/max(1,counts['combat_frames']),passive_idle_observation_fraction=counts['passive_idle_frames']/max(1,counts['combat_frames']),
                method='actual effective inputs; observation fractions, not exact continuous time; first elimination does not identify who fired the lethal projectile')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();result=analyze(a.path)
    out=a.out or (a.path if a.path.is_dir() else a.path.parent)/'analysis.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('combat_frames','actual_fire_frames','actual_network_pressure_shots','contact_approved_frames','contact_unapproved_fire_frames','stationary_observation_fraction')},ensure_ascii=False))
