import tempfile
import unittest
from pathlib import Path
import numpy as np


class NeuralTrainingTests(unittest.TestCase):
    def test_bc_learns_actual_action_and_preserves_holdout(self):
        from tools.train_neural import train_bc
        from src.neural.features import FEATURES
        from src.neural.network import NumpyPolicy
        rng=np.random.default_rng(71);x=np.zeros((160,FEATURES),dtype='float32');x[:,0]=rng.normal(size=160);move=np.where(x[:,0]>0,3,6)
        with tempfile.TemporaryDirectory() as d:
            data=Path(d)/'data.npz';out=Path(d)/'model.npz'
            np.savez(data,x=x,move=move,fire=np.zeros(160,dtype='float32'),value=np.full(160,np.nan,dtype='float32'),split=np.r_[np.zeros(128),np.ones(32)])
            report=train_bc(data,out,seconds=10,epochs=40,seed=4,resource_check=lambda:True)
            self.assertGreater(report['train_accuracy'],.9)
            self.assertGreater((NumpyPolicy(out).predict(x[128:])[:,:9].argmax(-1)==move[128:]).mean(),.65)
            self.assertEqual(report['validation_rows'],32);self.assertFalse(report['validation_used_for_gradients'])

    def test_gae_does_not_bootstrap_across_terminal(self):
        from tools.train_neural import generalized_advantage
        import torch
        rewards=torch.tensor([[1.],[0.]]);values=torch.tensor([[.2],[100.]])
        advantage,returns=generalized_advantage(rewards,values,torch.tensor([[True],[False]]),torch.tensor([0.]))
        self.assertAlmostEqual(returns[0,0].item(),1.,places=5)

    def test_geometry_drift_is_rejected_and_validation_sources_are_never_opened(self):
        import json
        from tools.train_neural import training_layouts
        with tempfile.TemporaryDirectory() as d:
            data=Path(d)/'data.npz';manifest=data.with_suffix('.json')
            manifest.write_text(json.dumps(dict(sources=[dict(split='validation',path=str(Path(d)/'missing.jsonl'))])))
            self.assertGreater(len(training_layouts(data)),0)
            raw=Path(d)/'changed.jsonl';raw.write_text('{}\n')
            manifest.write_text(json.dumps(dict(sources=[dict(split='train',path=str(raw),sha256='wrong')])))
            with self.assertRaises(ValueError):training_layouts(data)

    def test_source_freeze_contains_runtime_dependencies(self):
        from tools.official_ai.artifacts import freeze_sources
        with tempfile.TemporaryDirectory() as d:
            manifest=freeze_sources(Path(d));names={k.replace('\\','/') for k in manifest}
            self.assertTrue({'src/arena.py','src/botgeom.py','tools/evaluate_neural_sim.py'}<=names)

if __name__=='__main__':unittest.main()
