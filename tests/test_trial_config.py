import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path


class TrialConfigTests(unittest.TestCase):
    def test_legacy_horizon_override_keeps_matching_prefire_until_explicitly_split(self):
        from tools.official_ai.trial_config import resolve_trial
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trial.json';path.write_text(json.dumps({'horizon':.45}))
            _,options,_=resolve_trial('neural',config_path=path)
            self.assertEqual(options['shot_horizon'],.45)
            path.write_text(json.dumps({'horizon':.35,'shot_horizon':.55}))
            _,options,_=resolve_trial('neural',config_path=path)
            self.assertEqual((options['horizon'],options['shot_horizon']),(.35,.55))

    def test_trial_config_binds_models_and_explicit_override_without_mutating_defaults(self):
        from tools.official_ai.trial_config import resolve_trial
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trial.json'
            path.write_text(json.dumps(dict(model='models/neural/ppo-v3.npz',blend=1.5,fire_model='models/neural/ppo-v3.npz',fire_options={'threshold':.15})))
            model,options,evidence=resolve_trial('neural',Path('models/neural/bc-v2.npz'),path)
            self.assertEqual(model.name,'bc-v2.npz');self.assertTrue(model.is_absolute())
            self.assertEqual(options['blend'],1.5);self.assertEqual(options['fire_options']['threshold'],.15)
            self.assertEqual(len(evidence['sha256']),64);self.assertIn('ppo-v3',evidence['raw_text'])

    def test_pure_trial_routes_to_configured_pure_checkpoint_and_honors_explicit_override(self):
        from tools.official_ai.trial_config import resolve_trial
        with patch('tools.official_ai.trial_config.settings',return_value=dict(model=Path('models/neural/fixture-hybrid.npz'),pure_model=Path('models/neural/fixture-pure.npz'))):
            model,options,evidence=resolve_trial('pure')
            self.assertEqual(model.name,'fixture-pure.npz')
            model,_,_=resolve_trial('pure',model=Path('models/neural/explicit.npz'))
            self.assertEqual(model.name,'explicit.npz')


if __name__=='__main__':unittest.main()
