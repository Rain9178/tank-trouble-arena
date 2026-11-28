"""Derived evidence view; source protocols and interruption statuses stay intact."""
from pathlib import Path
from datetime import datetime,timezone
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.bundle_distribution import load_binding,verify_combination,recording_materials
from tools.official_ai.league import write_journal
from tools.stream_records import file_identity


def combine(root):
    root=Path(root).resolve();base=root/'reports/optimization-2026-11-22';output=base/'final-combined.json'
    if output.exists():
        verify_combination(root,json.loads(output.read_text(encoding='utf8')));return output
    original=load_binding(root)
    if not original:raise ValueError('original frozen selection is missing')
    allowed=set(original[0]['case_identities'].values());selected=original[1]['selected']
    cases=[];sources=[];sessions=set();contents=set();case_ids=set();paths=set();evidence={}
    for name in ('final-v1.json','supplement-v1.json'):
        data=json.loads((base/name).read_text(encoding='utf8'))
        if data.get('status')=='running' or not data.get('postprocessing_finished_at'):raise ValueError('source protocol not sealed')
    for journal,binding_name in (('final-v1.json','final-binding.json'),('supplement-v1.json','supplement-binding.json')):
        state=json.loads((base/journal).read_text(encoding='utf8'));bundle,plan,_=load_binding(root,binding_name)
        if state.get('status')=='running':raise ValueError('source protocol still running')
        if plan['selected']['candidate_id']!=selected['candidate_id'] or state['selected']['candidate_id']!=selected['candidate_id']:raise ValueError('selection changed between protocols')
        planned={case['id']:case for case in plan['cases']}
        for case in state['cases']:
            expected=bundle['case_identities'].get(case['id'])
            if case['id'] in case_ids or expected not in allowed:raise ValueError('duplicate case or different frozen controller')
            case_ids.add(case['id'])
            if any(case.get(key)!=planned[case['id']].get(key) for key in ('variant','model','controller_config')) or case.get('role')!='validation':raise ValueError('case differs from its validation plan')
            if case.get('results') is not None and case.get('status') in ('complete','partial'):
                actual=recording_materials(case)
                if case.get('identity_verified') is not True or case.get('candidate_id')!=expected or actual['candidate_id']!=expected:raise ValueError('actual recorded controller not verified')
                path=Path(case['path']).resolve();session=actual['session_id'];digest=actual['files']['observations.jsonl']['sha256']
                if session in sessions or str(path) in paths or digest in contents:raise ValueError('duplicate recording session or content')
                sessions.add(session);paths.add(str(path));contents.add(digest);evidence[case['id']]=actual
            cases.append(dict(case,source_protocol=journal))
        sources.append(dict(journal=journal,journal_identity=file_identity(base/journal),binding=binding_name,binding_identity=file_identity(base/binding_name),status=state['status']))
    state=dict(status='complete' if all(source['status']=='complete' for source in sources) else 'stopped',role='validation',selected=selected,cases=cases,source_protocols=sources,recording_evidence=evidence,
               generated=datetime.now(timezone.utc).isoformat(),scope='Same preselected controller identities, original and resource-only supplement. Partial original stays partial; no selection/tuning from validation; all unique known settlements retained.')
    verify_combination(root,state);write_journal(output,state);return output


if __name__=='__main__':print(combine(ROOT))
