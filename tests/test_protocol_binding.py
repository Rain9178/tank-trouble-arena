import hashlib
import json
import tempfile
import unittest
from pathlib import Path


class ProtocolBindingTests(unittest.TestCase):
    def test_missing_plan_is_recovered_from_exact_committed_bytes_without_reselection(self):
        from tools.official_ai.protocol_guard import materialize_binding
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bundle=root/'bundle.json';plan=root/'plan.json';selection=root/'selection.json'
            bundle.write_text(json.dumps(dict(plan_text='{"plan": 1}',selection_text='{"selected": "frozen"}')))
            selection.write_text('{"selected": "frozen"}')
            materialize_binding(bundle,plan,selection);self.assertEqual(plan.read_text(),'{"plan": 1}')
            plan.write_text('changed')
            with self.assertRaises(ValueError):materialize_binding(bundle,plan,selection)

    def test_plan_bytes_and_start_gate_are_checked_before_any_claim(self):
        from tools.official_ai.protocol_guard import verify_binding
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plan.json';plan=dict(role='validation',not_before='2026-11-22T11:30:00+00:00',deadline='2026-11-22T13:35:00+00:00',cases=[dict(id='one',variant='neural',model='one',seconds=900)])
            raw=json.dumps(plan).encode();path.write_bytes(raw)
            binding=dict(plan_sha256=hashlib.sha256(raw).hexdigest(),not_before=plan['not_before'],deadline=plan['deadline'],hashes={},case_identities={'one':'identity'})
            resolver=lambda *args:{'candidate_id':'identity'}
            from datetime import datetime
            start=datetime.fromisoformat(plan['not_before']).timestamp()
            with self.assertRaises(TimeoutError):verify_binding(path,binding,now=start-1,resolver=resolver)
            verify_binding(path,binding,now=start,resolver=resolver)
            plan['cases'][0]['model']='changed';path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):verify_binding(path,binding,now=start,resolver=resolver)

    def test_owner_claim_is_exclusive_and_shortened_window_is_partial(self):
        from tools.official_ai.protocol_guard import claim,completion
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trial.json'
            with claim(path,[]):
                with self.assertRaises(FileExistsError):
                    with claim(path,[]):pass
            self.assertFalse(path.exists())
        self.assertEqual(completion(900,210,210.1,'fixed_window_complete'),'partial')
        self.assertEqual(completion(900,900,900.1,'fixed_window_complete'),'complete')


if __name__=='__main__':unittest.main()
