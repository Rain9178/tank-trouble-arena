"""Protocol integration boundaries without opening a browser or taking a lock."""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch


class ProtocolExecutionTests(unittest.TestCase):
    def test_prelaunch_resource_refusal_is_unscored_and_waits_before_next_case(self):
        from tools.official_ai import protocol as app
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=self.plan(root,cases=[dict(id='one',variant='strong',seconds=30),dict(id='two',variant='strong',seconds=30)])
            journal=root/'result.json';clock=[time.time()];calls=[];waiting=[]
            class Refusal(RuntimeError):
                stage='prelaunch_headroom';evidence={'reason':'low_memory'};browser_started=False
            def refuse(**kwargs):calls.append(clock[0]);raise Refusal('low startup memory')
            def sleep(seconds):waiting.append(seconds);clock[0]+=400
            with ExitStack() as stack:
                mocks=dict(critical_files=lambda:[],resolve_trial=lambda *args:(None,{},None),FightingIdle=lambda:lambda:True,ResourceBudget=lambda *args:lambda:True,free_slot=lambda:True,run=refuse,
                           write_report=lambda path:None,build=lambda base:None,current_identity=lambda *args:dict(candidate_id='same'))
                for name,value in mocks.items():stack.enter_context(patch.object(app,name,value))
                stack.enter_context(patch.object(app,'ResourceUnavailable',Refusal,create=True))
                stack.enter_context(patch.object(app.time,'time',side_effect=lambda:clock[0]))
                stack.enter_context(patch.object(app.time,'sleep',side_effect=sleep))
                app.execute(plan,journal)
            data=json.loads(journal.read_text());self.assertEqual(len(calls),1);self.assertTrue(waiting)
            case=data['cases'][0];self.assertEqual(case['status'],'not_started');self.assertEqual(case['actual_seconds'],0)
            self.assertEqual(case['stop_reason'],'resource_busy');self.assertEqual(case['resource_cooldown_seconds'],60)
            self.assertNotIn('results',case);self.assertEqual(data['status'],'stopped')

    def test_resource_stop_waits_instead_of_spending_remaining_cases_on_browser_restarts(self):
        from tools.official_ai.protocol import execute
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=self.plan(root,cases=[dict(id='one',variant='strong',seconds=30),dict(id='two',variant='strong',seconds=30)])
            journal=root/'result.json';(root/'observed').mkdir();calls=[];clock=[time.time()]
            class StartCheck:
                evidence=dict(reason='low_memory')
                def __call__(self):return not calls
            def fake_run(**kwargs):
                calls.append(True)
                return dict(path=str(root/'observed'),results=dict(wins=0,losses=1,draws=0,timing={}),elapsed=20.,stop_reason='resource_busy')
            analysis=dict(actual_fire_frames=0,actual_network_pressure_shots=0,stationary_observation_fraction=0,contact_approved_frames=0,contact_unapproved_fire_frames=0)
            with ExitStack() as stack:
                stack.enter_context(patch('src.leaderboard.LocalLeaderboard',side_effect=RuntimeError('test board unavailable')))
                stack.enter_context(patch('tools.official_ai.protocol.ResourceBudget',return_value=StartCheck(),create=True))
                mocks=dict(critical_files=lambda:[],resolve_trial=lambda *args:(None,{},None),FightingIdle=lambda:lambda:True,free_slot=lambda:True,run=fake_run,
                           analyze=lambda path:analysis,write_report=lambda path:None,build=lambda base:None,current_identity=lambda *args:dict(candidate_id='same'),recorded_identity=lambda case:dict(candidate_id='same'))
                for name,value in mocks.items():stack.enter_context(patch('tools.official_ai.protocol.'+name,value))
                stack.enter_context(patch('tools.official_ai.protocol.time.time',side_effect=lambda:clock[0]))
                stack.enter_context(patch('tools.official_ai.protocol.time.sleep',side_effect=lambda seconds:clock.__setitem__(0,clock[0]+100)))
                execute(plan,journal)
            data=json.loads(journal.read_text());self.assertEqual(len(calls),1);self.assertEqual(len(data['cases']),1)
            self.assertEqual(data['cases'][0]['status'],'partial');self.assertEqual(data['status'],'stopped')

    def plan(self, root, **updates):
        data=dict(role='development', deadline=datetime.fromtimestamp(time.time()+400, timezone.utc).isoformat(),
                  cases=[dict(id='short-rule',variant='strong',seconds=900)])
        data.update(updates)
        path=root/'plan.json';path.write_text(json.dumps(data),encoding='utf8')
        return path

    def test_validation_requires_binding_before_creating_claim_or_journal(self):
        from tools.official_ai.protocol import execute
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=self.plan(root,role='validation');journal=root/'result.json'
            with patch('tools.official_ai.protocol.FightingIdle',side_effect=AssertionError('validation reached resource effects')), patch('tools.official_ai.protocol.run',side_effect=AssertionError('browser must remain closed')):
                with self.assertRaises(ValueError):execute(plan,journal)
            self.assertFalse(journal.exists());self.assertFalse(journal.with_suffix('.claim').exists())

    def test_binding_failure_precedes_claim_and_browser(self):
        from tools.official_ai.protocol import execute
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=self.plan(root,role='validation');journal=root/'result.json'
            binding=root/'binding.json';binding.write_text('{}')
            with patch('tools.official_ai.protocol.verify_binding',side_effect=TimeoutError('too early')) as verify, patch('tools.official_ai.protocol.run') as run:
                with self.assertRaises(TimeoutError):execute(plan,journal,binding_path=binding)
            verify.assert_called_once();run.assert_not_called()
            self.assertFalse(journal.exists());self.assertFalse(journal.with_suffix('.claim').exists())

    def test_shortened_window_and_identity_mismatch_are_retained_without_complete_status(self):
        from tools.official_ai.protocol import execute
        for actual_identity,expected in (('same','partial'),('changed','identity_mismatch')):
            with self.subTest(identity=actual_identity), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);plan=self.plan(root);journal=root/'result.json'
                def fake_run(**kwargs):
                    return dict(path=str(root/'observed'),results=dict(wins=0,losses=1,draws=0,timing={}),elapsed=kwargs['seconds']+.01,stop_reason='fixed_window_complete')
                analysis=dict(actual_fire_frames=0,actual_network_pressure_shots=0,stationary_observation_fraction=0,contact_approved_frames=0,contact_unapproved_fire_frames=0)
                (root/'observed').mkdir()
                with ExitStack() as stack:
                    stack.enter_context(patch('src.leaderboard.LocalLeaderboard',side_effect=RuntimeError('test board is intentionally unavailable')))
                    stack.enter_context(patch('tools.official_ai.protocol.ResourceBudget',return_value=lambda:True,create=True))
                    mocks=dict(critical_files=lambda:[],resolve_trial=lambda *args:(None,{},None),FightingIdle=lambda:lambda:True,
                               free_slot=lambda:True,run=fake_run,analyze=lambda path:analysis,write_report=lambda path:None,build=lambda base:None,
                               current_identity=lambda *args:dict(candidate_id='same'),recorded_identity=lambda case:dict(candidate_id=actual_identity))
                    for name,value in mocks.items():stack.enter_context(patch('tools.official_ai.protocol.'+name,value))
                    execute(plan,journal)
                data=json.loads(journal.read_text());case=data['cases'][0]
                self.assertEqual(case['status'],expected);self.assertEqual(data['status'],'stopped')
                self.assertEqual(case['planned_seconds'],900);self.assertLess(case['granted_seconds'],900)
                self.assertIn('action_phase_finished_at',case);self.assertIn('postprocessing_finished_at',case)
                self.assertEqual(case['identity_verified'],actual_identity=='same')


if __name__=='__main__':unittest.main()
