"""Bounded official Local-game experiment, using normal keyboard input only."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tools/browser_runtime'),str(ROOT)]
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import msvcrt
import time
import uuid
from datetime import timezone
from playwright.sync_api import sync_playwright
from tools.official_ai.navigation import enter_local
from tools.official_ai.observation import LocalReader,validate_snapshot
from tools.official_ai.strong_policy import StrongPolicy
from tools.official_ai.capture import capture_canvas,install_control_key_guard
from tools.official_ai.controls import dispatch,release_turns
from tools.official_ai.oracle import decide_with_oracle
from tools.official_ai.results import RoundLedger
from tools.official_ai.artifacts import freeze_sources
from tools.official_ai.reflex import ReflexController
from tools.official_ai.trial_config import resolve_trial
from tools.official_ai.trap_escape import HullTrapEscape, TrapEscape
from tools.official_ai.contact_approach import ContactApproachController
from tools.official_ai.contact_pose_search import ContactPoseSearchController
from tools.official_ai.waypoint_pressure import HybridWaypointController
from tools.official_ai.crossing_pressure import HybridCrossingController


class ResourceUnavailable(RuntimeError):
    """A measured resource refusal, distinct from a controller/game failure."""
    def __init__(self,stage,evidence=None,browser_started=False):
        super().__init__('resource unavailable at '+stage)
        self.stage=stage;self.evidence=dict(evidence or {});self.browser_started=browser_started


def run(seconds=60,visible=False,inspect=False,oracle=False,reflex_mode=False,variant='strong',model_path=None,neural_blend=None,report_root=None,deadline=None,stop_requested=None,controller_config=None,startup_check=None):
    from tools.fighting_idle import FightingIdle,AsyncFightingIdle
    from tools.official_ai.deadlines import RunBudget
    from tools.official_ai.league import write_journal
    from tools.resource_budget import ResourceBudget,BROWSER_START_FREE_GIB
    from src.arena import Action
    # Reserve cleanup time inside the caller's absolute deadline.
    budget=RunBudget(deadline-20 if deadline is not None else None,stop_requested);budget.check()
    cleanup=RunBudget(deadline)
    gate=FightingIdle()
    startup_check=startup_check or ResourceBudget(BROWSER_START_FREE_GIB)
    if not startup_check():raise ResourceUnavailable('prelaunch_headroom',getattr(startup_check,'evidence',{}))
    if not gate():raise ResourceUnavailable('prelaunch_activity',gate.evidence)
    budget.check();selected,options,config_evidence=resolve_trial(variant,model_path,controller_config)
    if variant in ('neural','pure'):model_path=selected
    if neural_blend is None:neural_blend=options.get('blend',.75)
    output=(Path(report_root) if report_root else ROOT/'reports/strong-ai-2026-11-21')/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True,exist_ok=False)
    session_id=uuid.uuid4().hex
    created=time.monotonic();started=None;page=context=canvas=reader=reflex=monitor=manager=None
    held=set();count=valid=latency_count=0;latency_total=latency_max=0.;rounds={};view=[];snap=None;ledger=RoundLedger()
    neural_decisions=neural_overrides=0
    hull_escape=options.get('hull_trap_escape',False)
    escape=HullTrapEscape() if hull_escape else TrapEscape() if options.get('trap_escape') else None
    stop_reason='fixed_window_complete';error=None;artifact_errors=[];report=None;resource_stage=None;resource_evidence=None
    lock=(ROOT/'experiments/official-ai-desktop.lock').open('a+b')
    try:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);budget.check()
        models=[model_path] if model_path else []
        if variant=='neural' and options.get('learned_fire') and options.get('fire_model'):models.append(options['fire_model'])
        if options.get('maze_route_model'):models.append(options['maze_route_model'])
        freeze_sources(output,model_paths=models)
        if config_evidence:(output/'controller-config.json').write_bytes(config_evidence['raw_text'].encode('utf8'))
        options=dict(options,agent_startup_timeout=min(10,max(.001,budget.remaining())))
        if options.get('contact_pose_search'):
            reflex=ContactPoseSearchController()
        elif options.get('contact_approach'):
            reflex=ContactApproachController()
        elif options.get('waypoint_pressure'):
            reflex=HybridWaypointController(model_path=model_path,neural_blend=neural_blend,
                                            neural_options=options)
        elif options.get('crossing_pressure'):
            reflex=HybridCrossingController(model_path=model_path,neural_blend=neural_blend,
                                             neural_options=options)
        elif reflex_mode or variant!='strong':
            reflex=ReflexController(variant=variant,model_path=model_path,neural_blend=neural_blend,neural_options=options)
        if options.get('maze_route_model'):
            from tools.official_ai.pure_maze import PureMazePolicy
            reflex.pure=PureMazePolicy(reflex.pure,options['maze_route_model'],
                                       neural_guard=options.get('neural_guard',False),close_shot=options.get('close_shot',False))
        if getattr(reflex,'external',None):(output/'local-agent-config.json').write_bytes(reflex.external.config_bytes)
        budget.check();manager=sync_playwright();p=manager.__enter__()
        context=p.chromium.launch_persistent_context(str(ROOT/'experiments/official-ai-browser'),
            executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=not visible,
            chromium_sandbox=True,ignore_default_args=['--unsafely-disable-devtools-self-xss-warnings','--enable-unsafe-swiftshader'],
            viewport={'width':1280,'height':800},timeout=budget.timeout_ms(30000))
        page=context.pages[0];page.set_default_timeout(budget.timeout_ms(5000));page.set_default_navigation_timeout(budget.timeout_ms(30000))
        if not gate.refresh():raise ResourceUnavailable('post_browser_launch',gate.evidence,True)
        canvas=enter_local(page,output,budget=budget);budget.check();install_control_key_guard(page)
        if not gate.refresh():raise ResourceUnavailable('post_game_load',gate.evidence,True)
        monitor=AsyncFightingIdle(gate,initial=True);reader=LocalReader(page)
        policy=StrongPolicy() if reflex is None else None
        started=time.monotonic();last_save=0
        with (output/'observations.jsonl').open('w',encoding='utf8',buffering=1) as log:
            while time.monotonic()-started<seconds:
                budget.check()
                if not monitor():
                    stop_reason='resource_busy';resource_stage='playing';resource_evidence=monitor.evidence;break
                release_turns(page,held);tick=time.monotonic();snap=reader.read();count+=1;ledger.feed(snap)
                # Invalid observations must reach the controller to reset contact dwell.
                action=reflex.step(reader,snap,held) if reflex else policy.decide(snap) if not snap else decide_with_oracle(reader,policy,snap,oracle)
                metadata=reflex.last if reflex else policy.last
                if 'neural_action_retained' in metadata:
                    neural_decisions+=1
                    neural_overrides+=not metadata['neural_action_retained']
                if escape is not None:
                    correction=escape.step(snap,action)
                    if correction!=action:
                        metadata=dict(metadata,mode='trap-escape',turn_seconds=0,
                                      trap_escape=dict(pulse_started=escape.started,detonation_modeled=False))
                        action=correction
                if snap:
                    value=metadata.get('decision_ms',0);latency_total+=value;latency_max=max(latency_max,value);latency_count+=1
                    if validate_snapshot(snap,allow_special=True):valid+=1
                    rounds[snap.get('round_id')]=snap.get('scores',[])
                own=next((t for t in (snap or {}).get('tanks',[]) if t['id']==snap.get('own_id')), {}) if snap else {}
                held,sent=dispatch(page,held,action,own.get('weapon',-1),metadata.get('turn_seconds',.1),tick)
                log.write(json.dumps({'t':tick-started,'snapshot':snap,'action':sent['effective_action'],'input':sent,'search':metadata})+'\n')
                if metadata.get('external',{}).get('status') in ('timeout','invalid_response'):
                    stop_reason='external_agent_unavailable';break
                if time.monotonic()-last_save>3:
                    budget.check()
                    try:
                        image=capture_canvas(canvas,budget.timeout_ms(1500))
                        (output/'latest.png').write_bytes(image)
                        if snap and snap.get('state')=='in round' and len(snap.get('tanks',[]))==2:(output/'combat.png').write_bytes(image)
                        view.append(page.evaluate('[scrollX,scrollY,innerWidth,innerHeight]'))
                    except Exception as exc:
                        if len(artifact_errors)<10:artifact_errors.append('periodic capture: '+str(exc))
                    last_save=time.monotonic()
                if inspect and snap and validate_snapshot(snap):
                    cold=reader.forecast(snap['own_id'],[dict(move=0,turn=0,turn_seconds=0)],
                        enemy_fire=[t['id'] for t in snap['tanks'] if t['id']!=snap['own_id']],own_fire=True,omit_projectiles=True)
                    (output/'cold-physics-check.json').write_text(json.dumps(cold,indent=2),encoding='utf8')
                    assert cold and cold['live_unchanged'] and cold['own_shot_tested'] and cold['test_only'];break
                budget.pause(page,max(1,int(((.05 if reflex else .1)-(time.monotonic()-tick))*1000)))
    except ResourceUnavailable as exc:
        stop_reason='resource_busy';resource_stage=exc.stage;resource_evidence=exc.evidence
    except InterruptedError:
        stop_reason='requested_stop'
    except Exception as exc:
        stop_reason='deadline' if budget.remaining()<=0 else 'error';error=f'{type(exc).__name__}: {exc}'
    finally:
        # Release first, then persist the ledger. Images and replay are optional.
        if page is not None:
            for key in ('ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'):
                try:page.keyboard.up(key)
                except Exception:pass
        provenance=reflex.provenance() if reflex else {}
        if escape is not None:provenance=dict(provenance,trap_escape=True)
        if hull_escape:provenance['hull_trap_escape']=True
        if neural_decisions:
            provenance.update(neural_decisions=neural_decisions,rule_overrides=neural_overrides,
                              neural_retained=1-neural_overrides/neural_decisions)
        report=dict(session_id=session_id,path=str(output),observations=count,valid=valid,elapsed=max(0,time.monotonic()-started) if started is not None else 0,
                    total_elapsed=max(0,time.monotonic()-created),rounds_seen=len(rounds),last_scores=snap.get('scores') if snap else None,
                    decision_ms_mean=latency_total/max(1,latency_count),decision_ms_max=latency_max,view=view,results=ledger.report(),
                    oracle=provenance.get('physics_shield',oracle),pipeline=provenance.get('pipeline','synchronous'),controller=provenance,variant=variant,
                    opponent='Laika',game_origin='official-local',neural_blend=neural_blend if variant=='neural' else None,stop_reason=stop_reason,error=error,artifact_errors=artifact_errors,
                    resource_stage=resource_stage,resource_observation=resource_evidence if resource_evidence is not None else monitor.evidence if monitor else gate.evidence,forecast_horizon=reflex.horizon if reflex else None,
                    neural_model_sha256=(reflex.neural.sha256 if reflex.neural else reflex.pure.sha256 if reflex.pure else None) if reflex else None,
                    auxiliary_fire_model=reflex.worker_args[1] if reflex and reflex.neural and reflex.worker_args[2] else None,
                    auxiliary_fire_sha256=reflex.expected_fire_sha256 if reflex else None,controller_config=config_evidence)
        try:
            write_journal(output/'summary.json',report)
            if canvas is not None and cleanup.remaining()>2 and not (stop_requested and stop_requested()):
                try:(output/'final.png').write_bytes(capture_canvas(canvas,cleanup.timeout_ms(1500)))
                except Exception as exc:artifact_errors.append('final capture: '+str(exc))
            if snap:(output/'snapshot.json').write_text(json.dumps(snap,indent=2),encoding='utf8')
        finally:
            for resource in (reader,context,reflex,monitor):
                if resource is not None:
                    try:resource.close()
                    except Exception as exc:artifact_errors.append('cleanup: '+str(exc))
            if manager is not None:
                try:manager.__exit__(None,None,None)
                except Exception as exc:artifact_errors.append('browser driver cleanup: '+str(exc))
            lock.close()
        source=output/'observations.jsonl'
        if source.exists() and source.stat().st_size and cleanup.remaining()>5:
            try:
                from tools.official_ai.replay_export import export
                export(source,output/'replay.html',budget=cleanup)
            except Exception as exc:artifact_errors.append('replay: '+str(exc))
        write_journal(output/'summary.json',report);print(json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--visible',action='store_true');parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--oracle',action='store_true')
    parser.add_argument('--reflex',action='store_true')
    parser.add_argument('--variant',choices=('strong','neural','pure','contact','external'),default='strong')
    parser.add_argument('--model',type=Path);parser.add_argument('--neural-blend',type=float);parser.add_argument('--report-root',type=Path)
    parser.add_argument('--controller-config',type=Path)
    parser.add_argument('--deadline');parser.add_argument('--stop-file',type=Path)
    args=parser.parse_args();deadline=datetime.fromisoformat(args.deadline.replace('Z','+00:00')).timestamp() if args.deadline else None
    result=run(args.seconds,args.visible,args.inspect,args.oracle,args.reflex,args.variant,args.model,args.neural_blend,args.report_root,deadline,
               stop_requested=args.stop_file.exists if args.stop_file else None,controller_config=args.controller_config)
    if result['stop_reason']=='error':raise SystemExit(1)
