import json
import tempfile
import unittest
from pathlib import Path
import numpy as np


def snapshot():
    return dict(version='index-YEK2KFUM.js',mode='client local',state='in round',own_id='a',round_id='r1',now=0,
                tanks=[dict(id='a',x=5,y=5,angle=0,weapon=-1),dict(id='b',x=15,y=5,angle=0,weapon=-1)],
                projectiles=[],walls=[[[0,0],[20,0],[20,.8],[0,.8]]],upgrades=[],unsupported=[])


class NeuralDataTests(unittest.TestCase):
    def test_features_are_finite_and_ego_translation_invariant(self):
        from src.neural.features import encode,FEATURES
        s=snapshot();a=encode(s)
        self.assertEqual(a.shape,(FEATURES,));self.assertTrue(np.isfinite(a).all())
        for t in s['tanks']:t['x']+=100;t['y']+=30
        s['walls']=[[[x+100,y+30] for x,y in p] for p in s['walls']]
        np.testing.assert_allclose(a,encode(s),atol=1e-6)

    def test_data_uses_effective_actions_and_never_splits_a_session(self):
        from tools.neural_dataset import build_dataset
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for i in range(4):
                p=Path(d)/str(i)/'observations.jsonl';p.parent.mkdir()
                row=dict(t=0,snapshot=snapshot(),action=dict(move=1,turn=-1,fire=False),
                         input=dict(intent=dict(move=-1,turn=1,fire=True),effective_action=dict(move=1,turn=-1,fire=False),suppression=None),search={})
                row['snapshot']['round_id']=f'r{i}'
                bad=dict(row,input=dict(row['input'],suppression='stale'))
                p.write_text(json.dumps(row)+'\n'+json.dumps(bad)+'\n'+ '{"partial":',encoding='utf8');paths.append(p)
            report=build_dataset(paths,Path(d)/'data.npz',stride=1)
            with np.load(Path(d)/'data.npz',allow_pickle=False) as a:
                self.assertEqual(len(a['x']),4);self.assertTrue((a['move']==4).all());self.assertTrue((a['fire']==0).all())
                self.assertFalse(set(a['session'][a['split']==0]) & set(a['session'][a['split']==1]))
            self.assertEqual(report['stale_excluded'],4);self.assertEqual(report['partial_lines'],4)

    def test_numpy_export_matches_training_network_and_rejects_schema_drift(self):
        import torch
        from src.neural.network import make_network,export_numpy,NumpyPolicy
        from src.neural.features import FEATURES
        torch.manual_seed(7);m=make_network();x=np.random.default_rng(3).normal(size=(3,FEATURES)).astype('float32')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'actor.npz';export_numpy(m,p,{'seed':7})
            actual=NumpyPolicy(p).predict(x);expected=m(torch.from_numpy(x)).detach().numpy()
            np.testing.assert_allclose(actual,expected,atol=2e-6)
            with self.assertRaises(ValueError):NumpyPolicy(p).predict(x[:,:-1])

if __name__=='__main__':unittest.main()
