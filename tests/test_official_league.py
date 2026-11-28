import unittest


class OfficialLeagueTests(unittest.TestCase):
    def test_candidate_selection_uses_only_known_rounds_and_rejects_empty_results(self):
        from tools.official_ai.league import select_candidate
        reports=[dict(model='a',results=dict(wins=4,losses=2,draws=2,unknown=100,completed=108)),
                 dict(model='b',results=dict(wins=3,losses=3,draws=2,completed=8))]
        self.assertEqual(select_candidate(reports)['model'],'a')
        with self.assertRaises(ValueError):select_candidate([dict(model='x',results=dict(wins=0,losses=0,draws=0,unknown=8))])

    def test_auxiliary_model_drift_is_checked_even_when_movement_model_is_unchanged(self):
        import hashlib,tempfile
        from pathlib import Path
        from tools.official_ai.league import verify_models
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'movement.npz';b=Path(d)/'fire.npz';a.write_bytes(b'move');b.write_bytes(b'fire')
            hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a,b)}
            verify_models(hashes);b.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_models(hashes)

if __name__=='__main__':unittest.main()
