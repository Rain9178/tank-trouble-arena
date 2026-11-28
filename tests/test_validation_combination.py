import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tests.test_bundle_distribution import final_fixture


def sources(root):
    base=final_fixture(root);first=json.loads((base/'final-v1.json').read_text())
    first['status']='stopped';case=first['cases'][0];case.update(status='partial',elapsed=20.,path=str(base/'run-one'),results=dict(wins=8,losses=2,draws=0))
    for name,session in (('run-one','first-session'),('run-two','second-session')):
        path=base/name;path.mkdir();(path/'summary.json').write_text(json.dumps(dict(session_id=session)));(path/'source_manifest.json').write_text('{}');(path/'observations.jsonl').write_text(session+'-observations')
    (base/'final-v1.json').write_text(json.dumps(first))
    bundle=json.loads((base/'final-binding.json').read_text());plan=json.loads(bundle['plan_text']);plan['cases'][0]['id']='supplement-one'
    import hashlib
    bundle['plan_text']=json.dumps(plan);bundle['plan_sha256']=hashlib.sha256(bundle['plan_text'].encode()).hexdigest();bundle['case_identities']={'supplement-one':'candidate'}
    (base/'supplement-binding.json').write_text(json.dumps(bundle))
    other=dict(first,status='complete',cases=[dict(case,id='supplement-one',path=str(base/'run-two'),status='complete',elapsed=60.,results=dict(wins=3,losses=1,draws=0))])
    (base/'supplement-v1.json').write_text(json.dumps(other));return base


class ValidationCombinationTests(unittest.TestCase):
    def test_partial_original_remains_partial_and_all_unique_known_rounds_are_retained(self):
        from tools.combine_validation import combine
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=sources(root)
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):path=combine(root)
            data=json.loads(path.read_text());self.assertEqual(data['status'],'stopped');self.assertEqual(len(data['cases']),2)
            from tools.official_ai.report_league import summarize
            row=summarize(path)['selected_validation'];self.assertEqual((row['wins'],row['losses']),(11,3))
            self.assertFalse(summarize(path)['hybrid_acceptance_supported']);self.assertEqual(len(data['source_protocols']),2)

    def test_running_sources_or_duplicate_recording_sessions_cannot_be_combined(self):
        from tools.combine_validation import combine
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=sources(root);path=base/'supplement-v1.json';data=json.loads(path.read_text());data['status']='running';path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):combine(root)
            data['status']='complete';path.write_text(json.dumps(data));(base/'run-two/summary.json').write_text('{"session_id":"first-session"}')
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):
                with self.assertRaises(ValueError):combine(root)

    def test_public_summary_uses_verified_combination_and_rejects_source_drift(self):
        from tools.combine_validation import combine
        from tools.bundle_distribution import final_results
        from tools.official_ai.report_league import write_report
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=sources(root)
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):path=combine(root)
            write_report(path)
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):result=final_results(root)
            self.assertEqual(result['validation'][0]['wins'],11);self.assertEqual(result['status'],'stopped')
            source=base/'supplement-v1.json';data=json.loads(source.read_text());data['cases'][0]['results']['wins']=1000;source.write_text(json.dumps(data))
            with self.assertRaises(ValueError):final_results(root)

    def test_late_postprocessing_and_replaced_recordings_cannot_be_published(self):
        from tools.combine_validation import combine
        from tools.bundle_distribution import final_results
        from tools.official_ai.report_league import write_report
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=sources(root);journal=base/'supplement-v1.json';data=json.loads(journal.read_text());data.pop('postprocessing_finished_at');journal.write_text(json.dumps(data))
            with self.assertRaises(ValueError):combine(root)
            data['postprocessing_finished_at']='sealed';journal.write_text(json.dumps(data))
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):path=combine(root)
            write_report(path);(base/'run-two/observations.jsonl').write_text('changed')
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):
                with self.assertRaises(ValueError):final_results(root)

    def test_reidentified_copy_of_same_observations_cannot_be_counted_twice(self):
        from tools.combine_validation import combine
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'project';base=sources(root);(base/'run-two/observations.jsonl').write_bytes((base/'run-one/observations.jsonl').read_bytes())
            with patch('tools.bundle_distribution.recorded',return_value=dict(candidate_id='candidate')):
                with self.assertRaises(ValueError):combine(root)


if __name__=='__main__':unittest.main()
