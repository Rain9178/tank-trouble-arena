import unittest
from copy import deepcopy
from src.arena import Action
from test_neural_data import snapshot


class NeuralLiveTests(unittest.TestCase):
    def test_missing_model_cannot_silently_become_a_neural_bot(self):
        from tools.official_ai.neural_policy import NeuralAdvisor
        with self.assertRaises(FileNotFoundError):NeuralAdvisor('missing-model-should-not-exist.npz')

    def test_default_network_follows_the_selected_checkpoint(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from src.neural.network import make_network,export_numpy
        from tools.official_ai.neural_policy import NeuralAdvisor
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'selected.npz';export_numpy(make_network(),path)
            with patch('tools.official_ai.variants.settings',return_value=dict(model=path)):
                self.assertEqual(NeuralAdvisor().path,path)

    def test_busy_training_lock_has_a_plain_language_status(self):
        import queue,sys,tempfile,threading
        from pathlib import Path
        from unittest.mock import patch
        sys.path.insert(0,str(Path('tools/official_ai').resolve()))
        from tools.official_ai.launcher import Runner
        with tempfile.TemporaryDirectory() as d:
            r=Runner.__new__(Runner);r.output=Path(d);r.messages=queue.Queue();r.stop=threading.Event();r.lock=None
            with patch('tools.official_ai.launcher.msvcrt.locking',side_effect=PermissionError(13,'busy')):r.work()
            status=' '.join(list(r.messages.queue));self.assertIn('训练',status);self.assertNotIn('PermissionError',status);self.assertTrue(r.stop.is_set())

    def test_network_prefers_action_but_cannot_select_predicted_death_or_other_round(self):
        import tempfile
        from pathlib import Path
        import torch
        from src.neural.network import make_network,export_numpy
        from tools.official_ai.neural_policy import NeuralAdvisor
        with tempfile.TemporaryDirectory() as d:
            model=make_network()
            with torch.no_grad():
                for p in model.parameters():p.zero_()
                model[4].bias[3]=5;model[4].bias[6]=4
            path=Path(d)/'actor.npz';export_numpy(model,path)
            bot=NeuralAdvisor(path,blend=5)
            predictions=[dict(move=0,turn=0,dead=False,clearance=5,angle=0,progress=0),dict(move=1,turn=0,dead=True,clearance=5,angle=0,progress=4),dict(move=-1,turn=0,dead=False,clearance=5,angle=0,progress=0)]
            forecast=dict(round_id='r1',live_unchanged=True,predictions=predictions)
            result=bot.choose(Action(),forecast,snapshot(),{})
            self.assertEqual(result.move,-1);self.assertTrue(bot.last['changed_rule_action'])
            forecast['round_id']='old';self.assertEqual(bot.choose(Action(1),forecast,snapshot(),{}),Action())

    def test_contact_is_selective_and_does_not_assert_touch_is_safe(self):
        from tools.official_ai.contact_policy import contact_goal
        s=snapshot();s['walls']=[];s['tanks'][1]['x']=10
        result=contact_goal(s)
        self.assertIsNotNone(result);self.assertNotEqual(tuple(result),(10,5))
        s['tanks'][1]['weapon']=3;self.assertIsNone(contact_goal(s))
        s['tanks'][1]['weapon']=-1;s['tanks'][1]['x']=50;self.assertIsNone(contact_goal(s))

    def test_hybrid_respects_direct_opponent_checkpoint_feature_semantics(self):
        import tempfile
        from pathlib import Path
        import torch
        from src.neural.network import make_network,export_numpy
        from tools.official_ai.neural_policy import NeuralAdvisor
        with tempfile.TemporaryDirectory() as directory:
            model=make_network()
            with torch.no_grad():
                for p in model.parameters():p.zero_()
                model[0].weight[0,92]=4;model[2].weight[0,0]=2;model[4].weight[3,0]=5
            path=Path(directory)/'direct.npz';export_numpy(model,path,{'feature_mode':'direct-opponent'})
            advisor=NeuralAdvisor(path,blend=5,margin=None)
            forecast=dict(round_id='r1',live_unchanged=True,predictions=[dict(move=m,turn=0,dead=False,clearance=5,angle=0,progress=0) for m in (0,1)])
            result=advisor.choose(Action(),forecast,snapshot(),dict(goal=(-15,5),steering=0))
            self.assertEqual(result.move,1)

if __name__=='__main__':unittest.main()
