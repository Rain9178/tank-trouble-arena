import json
import tempfile
import unittest
from pathlib import Path


class NeuralReportTests(unittest.TestCase):
    def test_hybrid_pass_does_not_claim_pure_neural_acceptance(self):
        from tools.official_ai.report_league import summarize
        cases=[dict(id='n',role='validation',variant='neural',model='n',status='complete',results=dict(wins=80,losses=20,draws=0)),
               dict(id='r',role='validation',variant='strong',model=None,status='complete',results=dict(wins=50,losses=50,draws=0)),
               dict(id='p',role='validation',variant='pure',model='p',status='complete',results=dict(wins=1,losses=99,draws=0))]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'j.json';path.write_text(json.dumps(dict(cases=cases,selected=dict(model='n'),status='complete')))
            report=summarize(path)
            self.assertTrue(report['hybrid_acceptance_supported']);self.assertFalse(report['pure_acceptance_supported'])
            self.assertFalse(report['all_neural_routes_supported'])

    def test_timing_and_special_presence_use_actual_rounds_without_averaging_session_medians(self):
        from tools.official_ai.report_league import summarize
        rows=[dict(result='win',combat_seconds=2.,special_present=False),dict(result='win',combat_seconds=4.,special_present=True),
              dict(result='loss',combat_seconds=45.,special_present=True)]
        cases=[dict(id='one',role='validation',variant='neural',candidate_id='n',status='complete',elapsed=60.,results=dict(wins=2,losses=1,draws=0,rounds=rows)),
               dict(id='two',role='validation',variant='neural',candidate_id='n',status='complete',elapsed=120.,results=dict(wins=1,losses=0,draws=0,rounds=[dict(result='win',combat_seconds=12.,special_present=False)]))]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'j.json';path.write_text(json.dumps(dict(cases=cases,selected=dict(candidate_id='n'),status='complete')))
            row=summarize(path)['selected_validation']
            self.assertEqual(row['timing']['median_win_combat_seconds'],4.)
            self.assertEqual(row['timing']['mean_win_combat_seconds'],6.)
            self.assertEqual(row['special_presence']['present'],dict(wins=1,losses=1,draws=0))
            self.assertEqual(row['special_presence']['absent'],dict(wins=2,losses=0,draws=0))
            self.assertEqual(row['tempo']['window_seconds'],180.)
            self.assertEqual(row['tempo']['wins_per_window_minute'],1.)

    def test_validation_keeps_configs_separate_and_excludes_pilot_or_missing_role(self):
        from tools.official_ai.report_league import summarize
        rows=[dict(id='fast',role='validation',variant='neural',model='same',controller_config='fast.json',candidate_id='fast-id',status='complete',results=dict(wins=9,losses=1,draws=0)),
              dict(id='native',role='validation',variant='neural',model='same',controller_config='native.json',candidate_id='native-id',status='complete',results=dict(wins=0,losses=10,draws=0)),
              dict(id='pilot',role='pilot',variant='neural',model='same',status='complete',results=dict(wins=1000,losses=0,draws=0))]
        rows.append(dict(rows[2],id='missing'));rows[-1].pop('role')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'j.json';path.write_text(json.dumps(dict(cases=rows,selected=dict(model='same',controller_config='fast.json',candidate_id='fast-id'),status='complete')))
            report=summarize(path);self.assertEqual(len(report['validation']),2)
            self.assertEqual(report['selected_validation']['wins'],9);self.assertEqual(report['selected_validation']['known_rounds'],10)

    def test_regenerating_development_report_cannot_overwrite_final_display(self):
        from tools.official_ai.report_league import write_report
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);final=root/'final-v1.json';dev=root/'development-v2.json'
            final.write_text(json.dumps(dict(cases=[dict(id='f',role='validation',variant='neural',model='m',status='complete',results=dict(wins=2,losses=1,draws=0))],selected=dict(model='m'),status='complete')))
            dev.write_text(json.dumps(dict(cases=[],selected=None,status='complete')))
            write_report(final);before=(root/'VALIDATION.json').read_bytes();write_report(dev)
            self.assertEqual((root/'VALIDATION.json').read_bytes(),before)
            self.assertTrue((root/'development-v2-report'/'VALIDATION.json').exists())

    def test_validation_never_pools_development_or_other_models(self):
        from tools.official_ai.report_league import summarize
        cases=[dict(id='dev',role='development',variant='neural',model='old',status='complete',results=dict(wins=20,losses=0,draws=0)),
               dict(id='test',role='validation',variant='neural',model='new',status='complete',results=dict(wins=0,losses=2,draws=0,unknown=8,opening_partial=1,unfinished=1)),
               dict(id='rule',role='validation',variant='strong',model=None,status='complete',results=dict(wins=1,losses=1,draws=0))]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'journal.json';p.write_text(json.dumps(dict(cases=cases,selected=dict(model='new'),model_hashes={},blend=.5,status='running')))
            r=summarize(p);n=next(x for x in r['validation'] if x['variant']=='neural')
            self.assertEqual(n['known_rounds'],2);self.assertEqual(n['wins'],0);self.assertEqual(n['unknown'],8)
            self.assertFalse(r['laika_advantage_supported']);self.assertFalse(r['rule_parity_supported']);self.assertEqual(len(r['development']),1)

    def test_a_measured_weaker_neural_bot_is_not_accepted_as_rule_parity(self):
        from tools.official_ai.report_league import summarize
        cases=[dict(id='n',role='validation',variant='neural',model='n',status='complete',results=dict(wins=400,losses=600,draws=0)),
               dict(id='r',role='validation',variant='strong',model=None,status='complete',results=dict(wins=450,losses=550,draws=0))]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'j.json';p.write_text(json.dumps(dict(cases=cases,selected=dict(model='n'),status='stopped')))
            self.assertFalse(summarize(p)['rule_parity_supported'])

    def test_draws_are_reported_separately_from_decisive_win_advantage(self):
        from tools.official_ai.report_league import summarize
        case=dict(id='n',role='validation',variant='neural',model='n',status='complete',results=dict(wins=30,losses=10,draws=60))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'j.json';p.write_text(json.dumps(dict(cases=[case],selected=dict(model='n'),status='stopped')))
            r=summarize(p);self.assertTrue(r['laika_advantage_supported'])
            self.assertEqual(r['validation'][0]['draws'],60);self.assertEqual(r['validation'][0]['decisive_win_fraction'],.75)

if __name__=='__main__':unittest.main()
