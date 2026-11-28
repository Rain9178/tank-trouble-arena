from contextlib import ExitStack,nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import tempfile
import time
import unittest
from src.arena import Action
from test_neural_data import snapshot


class RunDeadlineTests(unittest.TestCase):
    def test_expired_or_stopped_run_has_no_browser_or_artifact_side_effect(self):
        from tools.official_ai import evaluate_strong as app
        for stopped in (False,True):
            with tempfile.TemporaryDirectory() as directory,patch.object(app,'sync_playwright',side_effect=AssertionError('browser started')):
                expected=InterruptedError if stopped else TimeoutError
                with self.assertRaises(expected):app.run(deadline=None if stopped else time.time()-1,stop_requested=(lambda:True) if stopped else None,report_root=Path(directory))
                self.assertEqual(list(Path(directory).iterdir()),[])

    def test_navigation_timeout_is_clipped_to_remaining_deadline(self):
        from tools.official_ai.deadlines import RunBudget
        from tools.official_ai.navigation import enter_local
        budget=RunBudget(deadline=100.02,clock=lambda:100.)
        class Page:
            timeout=None
            def goto(self,url,**kwargs):self.timeout=kwargs['timeout'];raise TimeoutError('simulated bounded navigation')
        page=Page()
        with self.assertRaises(TimeoutError):enter_local(page,budget=budget)
        self.assertGreater(page.timeout,0);self.assertLessEqual(page.timeout,20)

    def exercise(self,directory,read_error=False,variant='pure',reflex_mode=True,startup_drop=False,escape_trial=False):
        from tools.official_ai import evaluate_strong as app
        (Path(directory)/'experiments').mkdir(exist_ok=True)
        class Clock:
            value=10.
            def __call__(self):self.value+=.01;return self.value
        clock=Clock();events=[];steps=[];capture_order=[]
        class Keyboard:
            held=set()
            def down(self,key):self.held.add(key);events.append(('down',key))
            def up(self,key):self.held.discard(key);events.append(('up',key))
        class Page:
            keyboard=Keyboard()
            def wait_for_timeout(self,ms):pass
            def evaluate(self,*args,**kwargs):return [0,0,1280,800]
            def set_default_timeout(self,*args):pass
            def set_default_navigation_timeout(self,*args):pass
            def screenshot(self,*args,**kwargs):raise RuntimeError('no screenshot')
            def is_closed(self):return False
        page=Page();closed=[];context=SimpleNamespace(pages=[page],close=lambda:closed.append(True))
        playwright=SimpleNamespace(chromium=SimpleNamespace(launch_persistent_context=lambda *a,**k:context))
        class Controller:
            neural=None;pure=SimpleNamespace(sha256='0'*64);horizon=0;worker_args=('pure',None,False);expected_fire_sha256=None
            last=dict(pipeline='direct-network',turn_seconds=0)
            def step(self,reader,state,held):steps.append(state);return Action(1) if state else Action()
            def close(self):pass
            def provenance(self):return dict(pipeline='direct-network',physics_shield=False,model_sha256='0'*64)
        class Reader:
            count=0
            def read(self):
                self.count+=1
                if escape_trial:
                    from test_trap_escape import corner
                    return corner(self.count / 5)
                if self.count==1:return dict(snapshot(),now=1,scores=[])
                if read_error:raise RuntimeError('reader failed during play')
                return None
            def close(self):pass
        class Gate:
            evidence={}
            def __call__(self):return True
            def refresh(self):return not startup_drop
            def close(self):pass
        def capture(*args,**kwargs):
            if not page.keyboard.held:
                capture_order.append(bool(list(Path(directory).glob('*/summary.json'))))
                raise RuntimeError('final capture failed')
            return b'png'
        def dispatch(page,held,action,*args,**kwargs):
            desired={'ArrowUp'} if action.move else set()
            for key in held-desired:page.keyboard.up(key)
            for key in desired-held:page.keyboard.down(key)
            return desired,dict(effective_action=asdict(action))
        with ExitStack() as stack:
            if escape_trial:
                stack.enter_context(patch.object(app,'resolve_trial',return_value=(Path('dummy.npz'),{'trap_escape':True},None)))
                stack.enter_context(patch.object(Controller,'step',return_value=Action()))
            stack.enter_context(patch.object(app,'ROOT',Path(directory)))
            stack.enter_context(patch.object(app,'sync_playwright',return_value=nullcontext(playwright)))
            stack.enter_context(patch.object(app,'ReflexController',return_value=Controller()))
            stack.enter_context(patch.object(app,'LocalReader',return_value=Reader()))
            stack.enter_context(patch.object(app,'StrongPolicy',side_effect=AssertionError('pure startup constructed rule planner')))
            stack.enter_context(patch.object(app,'enter_local',return_value=object()))
            stack.enter_context(patch.object(app,'install_control_key_guard',return_value=None))
            stack.enter_context(patch.object(app,'freeze_sources',return_value={}))
            stack.enter_context(patch.object(app,'capture_canvas',side_effect=capture))
            stack.enter_context(patch.object(app,'dispatch',side_effect=dispatch))
            stack.enter_context(patch.object(app.time,'monotonic',side_effect=clock))
            stack.enter_context(patch('tools.fighting_idle.FightingIdle',return_value=Gate()))
            stack.enter_context(patch('tools.fighting_idle.AsyncFightingIdle',return_value=Gate()))
            result=app.run(seconds=.5 if escape_trial else .2,variant=variant,reflex_mode=reflex_mode,report_root=Path(directory),startup_check=lambda:True)
        return result,events,steps,capture_order,closed

    def test_named_agent_variant_never_falls_through_to_rule_when_reflex_flag_omitted(self):
        for variant in ('pure','external','neural','contact'):
            with tempfile.TemporaryDirectory() as directory:
                result,*_=self.exercise(directory,variant=variant,reflex_mode=False)
                self.assertIsNone(result['error'],f'{variant} silently selected the rule controller')

    def test_summary_precedes_optional_capture_and_pure_never_constructs_rule_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            result,events,steps,order,closed=self.exercise(directory)
            self.assertTrue(order);self.assertTrue(all(order));self.assertTrue(closed)
            self.assertIn(None,steps);self.assertIn(('up','ArrowUp'),events)
            summary=json.loads((Path(result['path'])/'summary.json').read_text())
            import uuid
            self.assertEqual(uuid.UUID(summary['session_id']).hex,summary['session_id'])
            self.assertEqual(summary['results']['unfinished'],1);self.assertFalse(summary['oracle'])

    def test_midgame_failure_preserves_partial_ledger_and_releases_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            result,events,steps,order,closed=self.exercise(directory,read_error=True)
            self.assertEqual(result['stop_reason'],'error');self.assertIn('reader failed',result['error'])
            self.assertIn(('up','ArrowUp'),events);self.assertEqual(result['results']['unfinished'],1)
            self.assertTrue((Path(result['path'])/'summary.json').exists())

    def test_post_launch_resource_check_is_fresh_before_any_agent_input(self):
        with tempfile.TemporaryDirectory() as directory:
            result,events,steps,order,closed=self.exercise(directory,startup_drop=True)
            self.assertEqual(result['stop_reason'],'resource_busy')
            self.assertEqual(result['resource_stage'],'post_browser_launch')
            self.assertFalse(steps);self.assertFalse(any(kind=='down' for kind,key in events));self.assertTrue(closed)

    def test_trap_trial_dispatches_movement_and_records_enabled_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            result,events,*_=self.exercise(directory,variant='neural',escape_trial=True)
            self.assertIsNone(result['error'])
            self.assertTrue(result['controller']['trap_escape'])
            self.assertIn(('down','ArrowUp'),events)
            rows=[json.loads(line) for line in (Path(result['path'])/'observations.jsonl').read_text().splitlines()]
            escapes=[row for row in rows if row['search'].get('mode')=='trap-escape']
            self.assertEqual(sum(row['search']['trap_escape']['pulse_started'] for row in escapes),1)
            self.assertTrue(all(row['action']['move']==1 and not row['action']['fire'] for row in escapes))


if __name__=='__main__':unittest.main()
