import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class DashboardTests(unittest.TestCase):
    def test_resource_combination_shows_all_data_and_keeps_interruption_visible(self):
        from tools.official_ai.optimization_dashboard import build
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'final-v1.json').write_text(json.dumps(dict(status='stopped',cases=[])))
            case=dict(id='supplement-1',variant='neural',role='validation',candidate_id='chosen',identity_verified=True,status='complete',path=str(root/'run'),results=dict(wins=8,losses=2,draws=0))
            (root/'final-combined.json').write_text(json.dumps(dict(status='stopped',selected=dict(candidate_id='chosen'),source_protocols=[{},{}],cases=[case])))
            with patch('tools.official_ai.optimization_dashboard.verify_combination') as verify:page=build(root).read_text(encoding='utf8')
            verify.assert_called_once()
            self.assertIn('8 胜',page);self.assertIn('内存中断',page);self.assertIn('补充',page)

    def test_invalid_combination_cannot_overwrite_previous_visible_report(self):
        from tools.official_ai.optimization_dashboard import build
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'index.html').write_text('previous verified page')
            (root/'final-combined.json').write_text(json.dumps(dict(status='stopped',cases=[],source_protocols=[])))
            with self.assertRaises(ValueError):build(root)
            self.assertEqual((root/'index.html').read_text(),'previous verified page')

    def test_running_supplement_is_not_labeled_as_finished(self):
        from tools.official_ai.optimization_dashboard import build
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'final-v1.json').write_text(json.dumps(dict(status='stopped',cases=[])))
            (root/'supplement-v1.json').write_text(json.dumps(dict(status='running')))
            page=build(root).read_text(encoding='utf8');self.assertIn('补充对照进行中',page);self.assertNotIn('独立对照已结束',page)

    def test_final_cards_show_cumulative_fixed_candidate_and_finished_badge(self):
        from tools.official_ai.optimization_dashboard import build
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def case(name,wins,losses,identity='selected',verified=True):
                return dict(id=name,variant='neural',role='validation',candidate_id=identity,identity_verified=verified,status='complete',
                    path=str(root/name),results=dict(wins=wins,losses=losses,draws=0,rounds=[dict(result='win',combat_seconds=5.)]*wins))
            cases=[case('first',3,2),case('second',4,1),case('bad-identity',100,0,verified=False)]
            (root/'final-v1.json').write_text(json.dumps(dict(status='complete',selected=dict(candidate_id='selected'),cases=cases)))
            page=build(root).read_text(encoding='utf8')
            self.assertIn('7 胜',page);self.assertIn('3 负',page)
            self.assertNotIn('100 胜',page);self.assertNotIn('训练与对照进行中',page)
            self.assertIn('独立对照已结束',page);self.assertIn('LIVE_RESULTS.md',page)

    def test_active_student_pilot_is_retained_in_development_table(self):
        from tools.official_ai.optimization_dashboard import build
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'active-student-pilot-v1.json').write_text(json.dumps(dict(cases=[dict(id='active-pure',variant='pure',status='failed')],status='stopped')))
            build(root)
            self.assertIn('active-pure',(root/'DEVELOPMENT_RESULTS.md').read_text(encoding='utf8'))


if __name__=='__main__':unittest.main()
