import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.arena import Action
from test_neural_data import snapshot


class PurePolicyTests(unittest.TestCase):
    def test_launcher_selects_a_separate_pure_checkpoint_and_respects_explicit_override(self):
        from tools.official_ai.variants import variant_model
        config=dict(model=Path('hybrid.npz'),pure_model=Path('pure.npz'))
        self.assertEqual(variant_model(config,'pure'),Path('pure.npz'))
        self.assertEqual(variant_model(config,'neural'),Path('hybrid.npz'))
        self.assertEqual(variant_model(config,'pure',Path('explicit.npz')),Path('explicit.npz'))

    def test_pure_network_controls_all_actions_without_oracle_or_tactical_worker(self):
        import torch
        from src.neural.network import make_network,export_numpy
        from tools.official_ai.reflex import ReflexController
        from src.neural.features import encode
        class NoOracle:
            def forecast(self,*args,**kwargs):raise AssertionError('pure actor called physics')
        with tempfile.TemporaryDirectory() as directory:
            model=make_network()
            with torch.no_grad():
                for parameter in model.parameters():parameter.zero_()
                model[4].bias[8]=7;model[4].bias[9]=7
            path=Path(directory)/'pure.npz';export_numpy(model,path,{'feature_mode':'direct-opponent'})
            with patch('tools.official_ai.reflex.ProcessPoolExecutor',side_effect=AssertionError('pure actor started rules worker')):
                controller=ReflexController(variant='pure',model_path=path)
                try:
                    self.assertEqual(controller.step(NoOracle(),snapshot()),Action(-1,1,True))
                    self.assertEqual(controller.last['variant'],'pure');self.assertFalse(controller.last['physics_shield'])
                    description=controller.provenance()
                    self.assertFalse(description['physics_shield']);self.assertEqual(description['pipeline'],'direct-network')
                    self.assertEqual(len(description['model_sha256']),64)
                    bad=snapshot();bad['state']='between rounds';self.assertEqual(controller.step(NoOracle(),bad),Action())
                finally:controller.close()

    def test_sampled_actor_uses_network_distribution_without_rule_intervention(self):
        from src.neural.network import make_network,export_numpy
        from tools.official_ai.pure_policy import PurePolicy
        import torch
        with tempfile.TemporaryDirectory() as directory:
            model=make_network()
            with torch.no_grad():
                for p in model.parameters():p.zero_()
            path=Path(directory)/'sampled.npz';export_numpy(model,path,dict(feature_mode='direct-opponent',action_mode='sampled'))
            bot=PurePolicy(path);actions=[bot.step(None,snapshot()) for _ in range(30)]
            self.assertGreater(len({(a.move,a.turn) for a in actions}),1)
            self.assertTrue(any(a.fire for a in actions));self.assertTrue(any(not a.fire for a in actions))


if __name__=='__main__':unittest.main()
