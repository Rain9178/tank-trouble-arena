"""Run one immutable local protocol, serially and before its absolute deadline."""
from pathlib import Path
from datetime import datetime,timezone
from contextlib import redirect_stdout
import json
import os
import time
from tools.stream_records import file_identity
from tools.fighting_idle import FightingIdle
from tools.resource_budget import ResourceBudget,BROWSER_START_FREE_GIB
from .league import write_journal,verify_models,free_slot
from .trial_config import resolve_trial
from .evaluate_strong import run,ResourceUnavailable
from .analyze_run import analyze
from .report_league import write_report
from .optimization_dashboard import build
from .protocol_guard import validate_cases,claim,completion,verify_binding
from .candidate_identity import current as current_identity,recorded as recorded_identity
ROOT=Path(__file__).resolve().parents[2]


def critical_files():
    paths=[*sorted((ROOT/'src/strong').glob('*.py')),*sorted((ROOT/'src/neural').glob('*.py')),ROOT/'src/arena.py',ROOT/'src/botgeom.py']
    paths.extend(ROOT/'tools/official_ai'/name for name in ('reflex.py','pure_policy.py','neural_policy.py','neural_tactics.py','native_pressure.py','strong_policy.py','contact_policy.py','contact_gate.py','controls.py','observation.py','state_bridge.js','physics_bridge.js','oracle.py','navigation.py','capture.py','deadlines.py','results.py','evaluate_strong.py','trial_config.py','variants.py','protocol.py','protocol_guard.py','candidate_identity.py'))
    paths.extend(ROOT/'tools/official_ai'/name for name in ('trap_escape.py','contact_approach.py','contact_pose_search.py','waypoint_pressure.py','crossing_pressure.py','pure_maze.py'))
    return paths+[ROOT/'configs/neural-ai.json',ROOT/'configs/strong-ai.json',ROOT/'tools/resource_budget.py',ROOT/'tools/fighting_idle.py']


def stamp():return datetime.now(timezone.utc).isoformat()


def execute(plan_path,journal_path,binding_path=None):
    plan_path=Path(plan_path);journal_path=Path(journal_path)
    plan=json.loads(plan_path.read_text(encoding='utf8'));validate_cases(plan['cases'])
    validation=plan.get('role')=='validation' or any(case.get('role')=='validation' for case in plan['cases'])
    binding=None
    if validation:
        if binding_path is None:raise ValueError('validation requires its frozen selection binding')
        binding=json.loads(Path(binding_path).read_text(encoding='utf8'))
        verify_binding(plan_path,binding)
    end=datetime.fromisoformat(plan['deadline']).timestamp()
    if time.time()>=end-90:raise TimeoutError('no protocol budget')
    logs=[journal_path.parent/(case['id']+'-official.txt') for case in plan['cases']]
    with claim(journal_path,logs):return _execute_owned(plan_path,journal_path,plan,binding)


def _execute_owned(plan_path,journal_path,plan,binding):
    plan_path=Path(plan_path);journal_path=Path(journal_path);base=journal_path.parent
    if journal_path.exists():raise FileExistsError('choose a fresh journal; no automatic replay')
    end=datetime.fromisoformat(plan['deadline']).timestamp()
    if time.time()>=end-90:raise TimeoutError('no protocol budget')
    hashes={str(path):file_identity(path)['sha256'] for path in [*critical_files(),plan_path]}
    for case in plan['cases']:
        model,options,evidence=resolve_trial(case['variant'],case.get('model'),case.get('controller_config'))
        paths=([model] if case['variant'] in ('neural','pure') else [])+([Path(options['fire_model'])] if case['variant']=='neural' and options.get('learned_fire') else [])
        if options.get('maze_route_model'):paths.append(options['maze_route_model'])
        if case.get('controller_config'):paths.append(ROOT/case['controller_config'])
        for path in paths:hashes[str(path)]=file_identity(path)['sha256']
    state=dict(status='running',owner_pid=os.getpid(),started=stamp(),deadline=plan['deadline'],cases=[],selected=plan.get('selected'),hashes=hashes,role=plan.get('role','development'))
    stop=journal_path.with_suffix('.stop');gate=FightingIdle();startup=ResourceBudget(BROWSER_START_FREE_GIB);not_before=0.;write_journal(journal_path,state)
    try:
        for planned in plan['cases']:
            while time.time()<end-90 and not stop.exists() and (time.time()<not_before or not startup() or not gate() or not free_slot()):
                state['waiting']='resource cooldown, occupied game, fighting or insufficient browser startup headroom'
                state['startup_resource']=getattr(startup,'evidence',{});state['resume_not_before']=not_before;write_journal(journal_path,state);time.sleep(10)
            if time.time()>=end-90 or stop.exists():break
            state.pop('waiting',None);verify_models(hashes)
            identity=current_identity(planned['variant'],planned.get('model'),planned.get('controller_config'))['candidate_id']
            if binding and binding['case_identities'].get(planned['id'])!=identity:raise ValueError('candidate differs from bound final identity')
            granted=min(planned['seconds'],int(end-time.time()-40))
            case=dict(planned,role=planned.get('role',plan.get('role','development')),status='running',started=stamp(),candidate_id=identity,
                      planned_seconds=planned['seconds'],granted_seconds=granted);state['cases'].append(case);write_journal(journal_path,state)
            print(json.dumps(dict(start=case['id'],variant=case['variant'])),flush=True)
            try:
                with (base/(case['id']+'-official.txt')).open('x',encoding='utf8') as log,redirect_stdout(log):
                    result=run(seconds=granted,reflex_mode=True,variant=case['variant'],model_path=ROOT/case['model'] if case.get('model') else None,
                               report_root=base/(journal_path.stem+'-official'),deadline=end,stop_requested=stop.exists,controller_config=ROOT/case['controller_config'] if case.get('controller_config') else None)
                case.update(action_phase_finished_at=stamp(),path=result['path'],results=result['results'],elapsed=result['elapsed'],actual_seconds=result['elapsed'],stop_reason=result['stop_reason'],
                            status=completion(case['planned_seconds'],granted,result['elapsed'],result['stop_reason']))
                if result['stop_reason']=='resource_busy':
                    not_before=time.time()+60.;case['resource_cooldown_seconds']=60
                    case.update(resource_stage=result.get('resource_stage'),resource_observation=result.get('resource_observation'))
                state['action_phase_finished_at']=case['action_phase_finished_at']
                try:
                    observed=recorded_identity(case)['candidate_id'];case.update(observed_candidate_id=observed,identity_verified=observed==identity)
                except (OSError,ValueError,KeyError) as error:case.update(identity_verified=False,identity_error=str(error))
                if not case['identity_verified']:case['status']='identity_mismatch'
                verify_models(hashes)
                path=Path(result['path']);analysis=analyze(path);write_journal(path/'analysis.json',analysis)
                case.update(
                            analysis=dict(actual_fire_frames=analysis['actual_fire_frames'],network_pressure_shots=analysis['actual_network_pressure_shots'],stationary_fraction=analysis['stationary_observation_fraction'],contact_approved_frames=analysis['contact_approved_frames'],contact_unapproved_fire_frames=analysis['contact_unapproved_fire_frames']))
                try:
                    from src.leaderboard import LocalLeaderboard
                    from tools.leaderboard import import_run,export_html
                    labels={'strong':'规则基线','neural':'神经混合','pure':'纯神经','contact':'错位贴身'}
                    if case['variant'] in labels:
                        label=labels[case['variant']]+(' '+Path(case['model']).stem if case.get('model') else '')
                        board=LocalLeaderboard(ROOT/'experiments/leaderboard.sqlite');case['local_board']=import_run(board,path,label,observed_analysis=analysis);export_html(board,base/'leaderboard.html')
                except Exception as error:case['local_board_error']=str(error)
                print(json.dumps(dict(done=case['id'],wins=result['results']['wins'],losses=result['results']['losses'],draws=result['results']['draws'],timing=result['results']['timing'],activity=case['analysis'])),flush=True)
            except ResourceUnavailable as error:
                not_before=time.time()+60.
                case.update(status='not_started',actual_seconds=0,elapsed=0,stop_reason='resource_busy',resource_stage=error.stage,
                            resource_observation=error.evidence,browser_started=error.browser_started,resource_cooldown_seconds=60,action_phase_finished_at=stamp())
                print(json.dumps(dict(not_started=case['id'],reason='resource_busy',stage=error.stage)),flush=True)
            except Exception as error:case.update(status='failed',error=f'{type(error).__name__}: {error}');print(json.dumps(dict(failed=case['id'],error=case['error'])),flush=True)
            write_journal(journal_path,state);write_report(journal_path);build(base)
            case['postprocessing_finished_at']=stamp();write_journal(journal_path,state)
        state['status']='complete' if len(state['cases'])==len(plan['cases']) and all(c['status']=='complete' for c in state['cases']) else 'stopped'
    except Exception as error:state.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        state['ended']=stamp();write_journal(journal_path,state);write_report(journal_path);build(base)
        state['postprocessing_finished_at']=stamp();write_journal(journal_path,state)
