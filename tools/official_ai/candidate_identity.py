"""Content identities from recorded effective controllers, not their filenames."""
from pathlib import Path
import hashlib
import json
from tools.stream_records import file_identity
from .trial_config import resolve_trial
ROOT=Path(__file__).resolve().parents[2]


def runtime_names(variant,controller,available):
    names={'src/arena.py','tools/official_ai/reflex.py','tools/official_ai/controls.py','tools/official_ai/observation.py','tools/official_ai/state_bridge.js'}
    if variant in ('strong','neural','contact'):
        names.update(('src/botgeom.py','configs/strong-ai.json','tools/official_ai/strong_policy.py','tools/official_ai/oracle.py','tools/official_ai/physics_bridge.js'))
        names.update(name for name in available if name.startswith('src/strong/') and name.endswith('.py'))
    if variant in ('neural','pure'):names.update(('src/neural/features.py','src/neural/network.py'))
    if variant=='pure':
        names.add('tools/official_ai/pure_policy.py')
        names.update(name for name in ('src/neural/loading.py','src/neural/joint.py') if name in available)
        if controller.get('route_model_sha256'):
            names.update(('src/neural/maze_route.py','src/botgeom.py','tools/official_ai/pure_maze.py',
                          'tools/official_ai/evaluate_strong.py','src/strong/planner.py'))
    if variant=='neural':
        names.update(('tools/official_ai/neural_policy.py','tools/official_ai/neural_tactics.py'))
        if controller.get('fire_options',{}).get('proposal_gate')=='native':names.add('tools/official_ai/native_pressure.py')
        if controller.get('trap_escape') is True:
            names.update(('tools/official_ai/trap_escape.py','tools/official_ai/evaluate_strong.py'))
        if controller.get('hull_trap_escape') is True:
            names.add('tools/official_ai/contact_gate.py')
        if controller.get('waypoint_pressure') is True:
            names.update(('tools/official_ai/waypoint_pressure.py','tools/official_ai/contact_approach.py',
                          'tools/official_ai/contact_policy.py','tools/official_ai/contact_gate.py','tools/official_ai/evaluate_strong.py'))
        if controller.get('crossing_pressure') is True:
            names.update(('tools/official_ai/crossing_pressure.py','tools/official_ai/evaluate_strong.py'))
    if variant=='contact':
        names.update(('tools/official_ai/contact_policy.py','tools/official_ai/contact_gate.py'))
        if controller.get('contact_approach') is True or controller.get('contact_pose_search') is True:
            names.update(('tools/official_ai/contact_approach.py','tools/official_ai/evaluate_strong.py'))
        if controller.get('contact_pose_search') is True:
            names.add('tools/official_ai/contact_pose_search.py')
    return names


def describe(variant,controller,config_sha,sources):
    sources={key.replace('\\','/'):value for key,value in sources.items()};names=runtime_names(variant,controller,sources)
    if names-sources.keys():raise ValueError('missing decision-source identities: '+str(sorted(names-sources.keys())))
    fields=('pipeline','physics_shield','model_sha256','feature_mode','forecast_horizon','movement_blend','movement_margin','fire_options','auxiliary_fire_sha256')
    effective={key:controller.get(key) for key in fields}
    effective['shot_forecast_horizon']=controller.get('shot_forecast_horizon',None if variant=='pure' else controller.get('forecast_horizon'))
    effective['fire_options']=effective['fire_options'] or {}
    if variant=='neural' and controller.get('trap_escape') is True:effective['trap_escape']=True
    if variant=='neural' and controller.get('hull_trap_escape') is True:effective['hull_trap_escape']=True
    if variant=='neural' and controller.get('waypoint_pressure') is True:effective['waypoint_pressure']=True
    if variant=='neural' and controller.get('crossing_pressure') is True:effective['crossing_pressure']=True
    if variant=='pure' and controller.get('route_model_sha256'):effective['route_model_sha256']=controller['route_model_sha256']
    if variant=='contact' and controller.get('contact_approach') is True:effective['contact_approach']=True
    if variant=='contact' and controller.get('contact_pose_search') is True:effective['contact_pose_search']=True
    body=dict(variant=variant,effective=effective,config_sha256=config_sha,runtime={name:sources[name] for name in sorted(names)})
    identity=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(candidate_id=identity,description=body)


def current(variant,model=None,config=None):
    selected,options,evidence=resolve_trial(variant,model,config);pure=variant=='pure';neural=variant=='neural'
    horizon=max(.15,min(.6,float(options.get('horizon',.55)))) if neural else 0. if pure else .35
    controller=dict(pipeline='direct-network' if pure else 'reflex',physics_shield=not pure,
        model_sha256=file_identity(selected)['sha256'] if variant in ('neural','pure') else None,
        feature_mode=None,forecast_horizon=horizon,shot_forecast_horizon=None if pure else max(.15,min(.6,float(options.get('shot_horizon',horizon)))) if neural else .35,
        movement_blend=max(0,min(10,float(options.get('blend',.75)))) if neural else None,movement_margin=options.get('margin',1.) if neural else None,
        fire_options=dict(options.get('fire_options',{})) if neural else {},auxiliary_fire_sha256=file_identity(options['fire_model'])['sha256'] if neural and options.get('learned_fire') else None)
    if variant in ('neural','pure'):
        import numpy as np
        with np.load(selected,allow_pickle=False) as archive:controller['feature_mode']=json.loads(str(archive['metadata'])).get('feature_mode','navigation')
    if neural and options.get('trap_escape'):controller['trap_escape']=True
    if neural and options.get('hull_trap_escape'):controller.update(trap_escape=True,hull_trap_escape=True)
    if neural and options.get('waypoint_pressure'):controller['waypoint_pressure']=True
    if neural and options.get('crossing_pressure'):controller['crossing_pressure']=True
    if pure and options.get('maze_route_model'):
        controller.update(feature_mode='learned-maze',route_model_sha256=file_identity(options['maze_route_model'])['sha256'])
    if variant=='contact' and options.get('contact_approach'):controller['contact_approach']=True
    if variant=='contact' and options.get('contact_pose_search'):
        controller.update(contact_approach=True,contact_pose_search=True)
    sources={str(path.relative_to(ROOT)).replace('\\','/'):file_identity(path)['sha256'] for path in [*list((ROOT/'src').rglob('*.py')),*list((ROOT/'tools/official_ai').glob('*.py')),*list((ROOT/'tools/official_ai').glob('*.js')),ROOT/'configs/strong-ai.json']}
    config_sha=evidence['sha256'] if evidence else file_identity(ROOT/'configs/neural-ai.json')['sha256'] if neural else None
    return describe(variant,controller,config_sha,sources)


def recorded(case):
    path=Path(case['path']);path=path if path.is_absolute() else ROOT/path
    summary=json.loads((path/'summary.json').read_text(encoding='utf8'));sources=json.loads((path/'source_manifest.json').read_text(encoding='utf8'))
    controller=summary.get('controller')
    if not controller:raise ValueError('no recorded effective controller')
    evidence=summary.get('controller_config');normalized={key.replace('\\','/'):value for key,value in sources.items()}
    config_sha=evidence['sha256'] if evidence else normalized.get('configs/neural-ai.json') if case['variant']=='neural' else None
    return describe(case['variant'],controller,config_sha,sources)


def enrich(cases,require_current=False):
    result=[];cache={}
    for original in cases:
        case=dict(original)
        if case.get('status')!='complete' or case.get('role')!='development':result.append(case);continue
        try:
            actual=recorded(case);case.update(candidate_id=actual['candidate_id'],candidate_description=actual['description'])
            if case.get('elapsed',case.get('seconds',0))+0.05<case.get('seconds',0):raise ValueError('shortened fixed window')
            if require_current:
                key=(case['variant'],case.get('model'),case.get('controller_config'))
                if key not in cache:cache[key]=current(*key)['candidate_id']
                if cache[key]!=case['candidate_id']:raise ValueError('recorded controller identity differs from currently runnable version')
        except (OSError,ValueError,KeyError) as error:case.update(selection_excluded=str(error))
        result.append(case)
    return result
