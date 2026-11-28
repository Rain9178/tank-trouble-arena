import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
import numpy as np
import json
from unittest.mock import patch
from test_neural_data import snapshot


class DistilledPureTests(unittest.TestCase):
    def test_dataset_rows_are_traceable_and_interrupted_compression_never_promotes(self):
        from tools.distill_neural import dataset
        from tools.stream_records import file_identity
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);sources=[]
            for index,role in enumerate(('train','validation')):
                row=self.row();rid=f'round-{index}';row['snapshot']['round_id']=rid;row['search']['physics_oracle']['round_id']=rid;row['t']=index+.5
                source=root/f'{index}.jsonl';source.write_text(json.dumps(row)+'\n')
                sources.append(dict(path=str(source),sha256=file_identity(source)['sha256'],split=role))
            manifest=root/'sources.json';manifest.write_text(json.dumps({'sources':sources}))
            out=root/'good.npz';dataset(manifest,out,max_rows=2,stride=1)
            with np.load(out,allow_pickle=False) as arrays:
                self.assertEqual(arrays['source_index'].tolist(),[0,1]);self.assertEqual(arrays['record_index'].tolist(),[0,0])
                self.assertEqual(arrays['round_id'].tolist(),['round-0','round-1'])
                self.assertEqual(len(json.loads(str(arrays['sources_json']))),2)
                self.assertEqual(arrays['risk_pulse_seconds'].shape,(2,18))
            bad=root/'interrupted.npz'
            def interrupted(stream,**kwargs):stream.write(b'interrupted');raise OSError('simulated interruption')
            with patch('tools.distill_neural.np.savez_compressed',side_effect=interrupted):
                with self.assertRaises(OSError):dataset(manifest,bad,max_rows=2,stride=1)
            self.assertFalse(bad.exists());self.assertTrue(bad.with_suffix('.npz.part').exists())
            with self.assertRaises(ValueError):dataset(manifest,root/'oversize.npz',max_rows=50001)

    def test_unknown_or_different_turn_pulses_do_not_label_fixed30ms_actions_safe(self):
        from tools.distill_neural import extract_row
        row=self.row();prediction=dict(move=0,turn=1,dead=False)
        row['search']['physics_oracle']['predictions'].append(prediction)
        self.assertTrue(np.isnan(extract_row(row)['risk'][2]))
        prediction['turn_seconds']=.012
        self.assertTrue(np.isnan(extract_row(row)['risk'][2]))
        prediction['turn_seconds']=.03
        self.assertEqual(extract_row(row)['risk'][2],0)
        self.assertAlmostEqual(extract_row(row)['risk_pulse_seconds'][2],.03)

    def row(self):
        state=snapshot()
        forecast=dict(round_id=state['round_id'],live_unchanged=True,test_only=False,own_shot_tested=False,
                      predictions=[dict(move=0,turn=0,dead=False),dict(move=1,turn=0,dead=True)])
        return dict(snapshot=state,input=dict(effective_action=dict(move=0,turn=0,fire=False),suppression=None),search=dict(physics_oracle=forecast))

    def test_only_explicitly_predicted_actions_receive_risk_labels(self):
        from tools.distill_neural import extract_row
        row=self.row();sample=extract_row(row)
        self.assertEqual(sample['action'],0)
        self.assertEqual(sample['risk'][0],0);self.assertEqual(sample['risk'][3],1)
        self.assertTrue(np.isnan(sample['risk'][9:]).all())
        row['search']['shot_oracle']=dict(row['search']['physics_oracle'],own_shot_tested=True,predictions=[dict(move=0,turn=0,dead=True,own_shot_tested=True)])
        sample=extract_row(row);self.assertEqual(sample['risk'][9],1)

    def test_forecast_round_mismatch_and_stale_inputs_cannot_train(self):
        from tools.distill_neural import extract_row
        row=self.row();row['search']['physics_oracle']['round_id']='other'
        self.assertIsNone(extract_row(row))
        row=self.row();row['input']['suppression']='stale';self.assertIsNone(extract_row(row))

    def test_numpy_and_torch_joint_logits_match_and_no_rule_features_are_added(self):
        import torch
        from src.neural.joint import make_joint,export_joint,JointNetwork
        torch.manual_seed(71);model=make_joint();x=np.random.default_rng(71).normal(size=(3,96)).astype('float32')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'joint.npz';export_joint(model,path,{'stage':'test'})
            portable=JointNetwork(path)
            from src.neural.loading import load_actor
            self.assertIsInstance(load_actor(path),JointNetwork)
            np.testing.assert_allclose(portable.predict(x),model(torch.from_numpy(x)).detach().numpy(),rtol=1e-5,atol=1e-5)
            self.assertEqual(portable.metadata['feature_mode'],'direct-opponent')
            self.assertEqual(portable.predict(x).shape,(3,18))


if __name__=='__main__':unittest.main()
