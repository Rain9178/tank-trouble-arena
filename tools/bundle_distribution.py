"""Portable, essential-only config projections for a local review archive."""
from pathlib import Path
import hashlib
import json
import math
from tools.stream_records import file_identity
from tools.official_ai.candidate_identity import recorded


def load_binding(root,filename='final-binding.json'):
    if filename not in ('final-binding.json','supplement-binding.json'):raise ValueError('unknown protocol binding')
    path=Path(root)/'reports/optimization-2026-11-22'/filename
    if not path.exists():return None
    bundle=json.loads(path.read_text(encoding='utf8'));text=bundle['plan_text']
    if hashlib.sha256(text.encode('utf8')).hexdigest()!=bundle['plan_sha256']:raise ValueError('frozen plan bytes changed')
    plan=json.loads(text)
    if plan.get('role')!='validation':raise ValueError('distribution requires a validation binding')
    return bundle,plan,json.loads(bundle['selection_text'])


def local_path(root,value):
    path=(root/Path(value)).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('distribution reference leaves project')
    return path


def read_json(path):return json.loads(path.read_text(encoding='utf8')) if path.exists() else {}


def number(value,allow_none=False):
    if value is None and allow_none:return None
    if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('non-numeric controller option')
    return value


def distribution(root):
    root=Path(root).resolve();binding=load_binding(root);plan=binding[1] if binding else {};selection=binding[2] if binding else {}
    defaults=read_json(root/'configs/neural-ai.json');assets=[];identities=[];cases={}
    config=dict(default_variant='strong',report='reports/optimization-2026-11-22/index.html')
    def asset(value,role,expected=None):
        path=local_path(root,value)
        if path.suffix!='.npz' or not path.is_file():raise ValueError('required packaged model is missing')
        identity=file_identity(path)
        if expected and identity['sha256']!=expected:raise ValueError('selected model bytes changed')
        name=f'models/neural/review-{role}-{identity["sha256"][:12]}.npz';assets.append((path,name))
        identities.append(dict(role=role,path=name,**identity));return name
    for variant,fallback,key in (('neural','models/neural/ppo-v3.npz','model'),('pure','models/neural/pure-bc-v1.npz','pure_model')):
        case=next((case for case in plan.get('cases',[]) if case['variant']==variant),None);cases[variant]=case
        description=selection.get('case_descriptions',{}).get(case['id'],{}) if case else {};effective=description.get('effective',{})
        for name,expected in description.get('runtime',{}).items():
            if file_identity(local_path(root,name))['sha256']!=expected:raise ValueError('selected decision source differs from tested bytes')
        model=case['model'] if case else defaults.get(key,fallback)
        config[key]=asset(model,variant,effective.get('model_sha256'))
        if variant!='neural':continue
        raw=defaults
        if case and case.get('controller_config'):
            path=local_path(root,case['controller_config']);raw=read_json(path)
            if description.get('config_sha256') and file_identity(path)['sha256']!=description['config_sha256']:raise ValueError('selected controller config changed')
        config.update(blend=number(effective.get('movement_blend',raw.get('blend',.5))),margin=number(effective.get('movement_margin',raw.get('margin',1.)),True),
                      horizon=number(effective.get('forecast_horizon',raw.get('horizon',.55))),shot_horizon=number(effective.get('shot_forecast_horizon',raw.get('shot_horizon',raw.get('horizon',.55)))))
        options=effective.get('fire_options',raw.get('fire_options',{})) or {};clean={}
        for name,value in options.items():
            if name=='proposal_gate':
                if value!='native':raise ValueError('unsupported proposal gate for distribution')
                clean[name]=value
            elif name in ('threshold','max_distance','pressure_progress'):clean[name]=number(value,name=='pressure_progress')
            else:raise ValueError('unsupported private or unknown fire option')
        config['fire_options']=clean;expected=effective.get('auxiliary_fire_sha256')
        config['learned_fire']=bool(expected or raw.get('learned_fire'))
        if config['learned_fire']:config['fire_model']=asset(raw.get('fire_model',defaults.get('fire_model',model)),'fire',expected)
    weights=read_json(root/'configs/strong-ai.json').get('weights',{})
    weights={name:number(value) for name,value in weights.items() if name in ('progress','aim','clearance','hit','loss','stall')}
    generated={'configs/neural-ai.json':json.dumps(config,indent=2),'configs/strong-ai.json':json.dumps(dict(weights=weights),indent=2),
               'configs/local-agent.json':json.dumps(dict(protocol='tta-agent-v1',command=['$PYTHON','-B','tools/agents/numpy_agent.py','--model',config['pure_model']],timeout_ms=150),indent=2)}
    if cases['neural'] and cases['neural'].get('controller_config'):
        generated['configs/experiments/'+Path(cases['neural']['controller_config']).name]=json.dumps(config,indent=2)
    generated['PACKAGED_MODELS.json']=json.dumps(dict(models=identities,candidates={variant:binding[0]['case_identities'][case['id']] for variant,case in cases.items() if case},
        scope='Exact selected model and decision-code bytes; essential controller options and strong weights retained; configs normalized so config byte identities change.'),indent=2)
    return assets,generated


def recording_materials(case):
    path=Path(case['path']).resolve();summary=read_json(path/'summary.json')
    actual=recorded(case)['candidate_id']
    if actual!=case.get('candidate_id'):raise ValueError('recorded controller changed')
    session=summary.get('session_id')
    if not session:raise ValueError('recording session identity absent')
    files={name:file_identity(path/name) for name in ('summary.json','source_manifest.json','observations.jsonl')}
    return dict(session_id=session,candidate_id=actual,files=files)


def verify_combination(root,state):
    base=Path(root)/'reports/optimization-2026-11-22';sources=state.get('source_protocols',[])
    if [(item['journal'],item['binding']) for item in sources]!=[('final-v1.json','final-binding.json'),('supplement-v1.json','supplement-binding.json')]:raise ValueError('unknown combined protocol sources')
    cases=[];expected={};original=load_binding(root);selected=original[1]['selected']['candidate_id'];allowed=set(original[0]['case_identities'].values());sessions=set();contents=set();seen_evidence=set()
    for item in sources:
        if file_identity(base/item['journal'])!=item['journal_identity'] or file_identity(base/item['binding'])!=item['binding_identity']:raise ValueError('combined source drifted')
        source=read_json(base/item['journal']);bundle,plan,_=load_binding(root,item['binding'])
        if source['status']=='running' or not source.get('postprocessing_finished_at') or source['status']!=item['status'] or source['selected']['candidate_id']!=selected or plan['selected']['candidate_id']!=selected:raise ValueError('source state unsealed or selection changed')
        planned={case['id']:case for case in plan['cases']}
        for case in source['cases']:
            identity=bundle['case_identities'].get(case['id'])
            if case['id'] in expected or identity not in allowed:raise ValueError('unbound combined case')
            expected[case['id']]=identity;cases.append(dict(case,source_protocol=item['journal']))
            if any(case.get(key)!=planned[case['id']].get(key) for key in ('variant','model','controller_config')):raise ValueError('combined controller labels changed')
            if case.get('results') is not None and case.get('status') in ('complete','partial'):
                actual=recording_materials(case)
                if case.get('identity_verified') is not True or actual['candidate_id']!=identity or state.get('recording_evidence',{}).get(case['id'])!=actual:raise ValueError('recording evidence changed or unverified')
                digest=actual['files']['observations.jsonl']['sha256']
                if actual['session_id'] in sessions or digest in contents:raise ValueError('duplicate recording session or content')
                sessions.add(actual['session_id']);contents.add(digest);seen_evidence.add(case['id'])
    status='complete' if all(item['status']=='complete' for item in sources) else 'stopped'
    if state.get('cases')!=cases or state.get('status')!=status or state.get('selected',{}).get('candidate_id')!=selected:raise ValueError('derived view differs from source journals')
    if set(state.get('recording_evidence',{}))!=seen_evidence:raise ValueError('recording evidence coverage differs')
    return expected


def final_results(root):
    root=Path(root);base=root/'reports/optimization-2026-11-22';bound=load_binding(root)
    result=dict(status='pending',hybrid_acceptance_supported=None,pure_acceptance_supported=None,validation=[],scope='Sanitized frozen final protocol only; no raw sessions or global certification.')
    combined=base/'final-combined.json'
    supplement=base/'supplement-v1.json'
    if (base/'supplement-binding.json').exists() or supplement.exists():
        if not supplement.exists() or read_json(supplement).get('status')=='running' or not read_json(supplement).get('postprocessing_finished_at') or not combined.exists():return result
    journal=combined if combined.exists() else base/'final-v1.json';source=base/(journal.stem+'-report')/'VALIDATION.json'
    if not bound or not journal.exists() or not source.exists():return result
    bundle,plan,selection=bound;state=read_json(journal);raw=read_json(source)
    case_identities=verify_combination(root,state) if combined.exists() else bundle['case_identities']
    if state.get('status')=='running' or not state.get('postprocessing_finished_at') and not combined.exists():return result
    selected=plan.get('selected',{}).get('candidate_id')
    if raw.get('status')!=state.get('status') or raw.get('selected',{}).get('candidate_id')!=selected or state.get('selected',{}).get('candidate_id')!=selected:raise ValueError('final report differs from bound protocol')
    if any(case.get('identity_verified') is not True or case.get('candidate_id')!=case_identities.get(case['id']) for case in state.get('cases',[]) if case.get('results') is not None and case.get('status') in ('complete','partial')):raise ValueError('unverified final controller identity')
    from tools.official_ai.report_league import summarize
    computed=summarize(journal)
    fields=('variant','model','controller_config','candidate_id','wins','losses','draws','known_rounds','score','unknown','opening_partial','unfinished','timing','tempo')
    project=lambda rows:[{key:row.get(key) for key in fields} for row in rows]
    if project(raw.get('validation',[]))!=project(computed['validation']) or any(raw.get(key)!=computed[key] for key in ('status','hybrid_acceptance_supported','pure_acceptance_supported')):raise ValueError('derived public numbers differ from verified cases')
    if any(type(raw.get(key)) is not bool for key in ('hybrid_acceptance_supported','pure_acceptance_supported')):raise ValueError('missing final acceptance fields')
    result.update(status=state['status'],hybrid_acceptance_supported=raw['hybrid_acceptance_supported'],pure_acceptance_supported=raw['pure_acceptance_supported'],
                  final_plan_sha256=bundle['plan_sha256'],source_report=file_identity(source))
    if combined.exists():result['source_protocols']=state['source_protocols']
    allowed={bundle['case_identities'][case['id']]:case for case in plan['cases']}
    for row in raw.get('validation',[]):
        if row.get('candidate_id') not in allowed:raise ValueError('result contains an unbound candidate')
        expected=allowed[row['candidate_id']]
        if any(row.get(key)!=expected.get(key) for key in ('variant','model','controller_config')):raise ValueError('final candidate label differs from bound controller')
        clean={key:row.get(key) for key in ('variant','candidate_id','wins','losses','draws','known_rounds','score','unknown','opening_partial','unfinished')}
        clean['model']=Path(row['model']).name if row.get('model') else None
        clean['controller_config']=Path(row['controller_config']).name if row.get('controller_config') else None
        clean['timing']={key:row.get('timing',{}).get(key) for key in ('median_win_combat_seconds','mean_win_combat_seconds')}
        clean['tempo']={key:row.get('tempo',{}).get(key) for key in ('window_seconds','wins_per_window_minute','known_rounds_per_window_minute')}
        result['validation'].append(clean)
    return result
