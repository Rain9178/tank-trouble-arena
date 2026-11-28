import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.arena import Action
from test_neural_data import snapshot


class NeuralPressureTests(unittest.TestCase):
    def test_fast_movement_keeps_a_longer_native_prefire_check(self):
        from tools.official_ai.reflex import ReflexController
        from test_reflex_controller import Reader,packet,snapshot as frame
        class Strategy:
            last={}
            def decide(self,state):return Action()
        class Spy(Reader):
            def __init__(self):super().__init__();self.horizons=[]
            def forecast(self,*args,**kwargs):self.horizons.append(kwargs.get('horizon'));return super().forecast(*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.npz';self.model(path)
            bot=ReflexController(Strategy(),variant='neural',model_path=path,neural_blend=0,neural_options=dict(horizon=.35,shot_horizon=.55))
            try:
                bot.latest=packet(Action(0,0,True));reader=Spy();bot.step(reader,frame())
                self.assertEqual(reader.horizons,[.35,.55])
                self.assertEqual(bot.provenance()['shot_forecast_horizon'],.55)
            finally:bot.close()

    def model(self,path):
        import torch
        from src.neural.network import make_network,export_numpy
        m=make_network()
        with torch.no_grad():
            for p in m.parameters():p.zero_()
            m[4].bias[6]=5;m[4].bias[9]=4
        export_numpy(m,path)

    def test_residual_margin_preserves_a_substantially_better_rule_action(self):
        from tools.official_ai.neural_policy import NeuralAdvisor
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.npz';self.model(p);bot=NeuralAdvisor(p,blend=5,margin=1.)
            f=dict(round_id='r1',live_unchanged=True,predictions=[dict(move=1,turn=0,dead=False,progress=2,clearance=5,angle=0),dict(move=-1,turn=0,dead=False,progress=0,clearance=5,angle=0)])
            self.assertEqual(bot.choose(Action(1),f,snapshot(),{}).move,1)

    def test_learned_shot_requires_all_no_loss_futures_and_standard_weapon(self):
        from tools.official_ai.neural_tactics import NeuralTactics
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fire.npz';self.model(p);bot=NeuralTactics(p)
            s=snapshot();s['walls']=[];s['tanks'][1].update(x=5,y=-5);s['now']=10
            def base(this,state):this.last=dict(goal=(5,-5),aim=0,steering=0,decision_ms=0);return Action(1)
            with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base),patch.object(bot.planner,'shot_trial',return_value=dict(loss=False,win=False)):
                self.assertTrue(bot.decide(s).fire);self.assertTrue(bot.last['network_fire']['approved'])
            s['now']=11
            with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base),patch.object(bot.planner,'shot_trial',return_value=dict(loss=True,win=True)):
                self.assertFalse(bot.decide(s).fire)
            s['tanks'][1]['weapon']=3
            with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base):self.assertFalse(bot.decide(s).fire)

    def test_neural_horizon_reaches_movement_and_selected_action_prefire(self):
        from tools.official_ai.reflex import ReflexController
        from test_reflex_controller import Reader,packet,snapshot as frame
        class Strategy:
            last={}
            def decide(self,s):return Action()
        class Spy(Reader):
            def __init__(self):super().__init__();self.horizons=[]
            def forecast(self,*args,**kwargs):self.horizons.append(kwargs.get('horizon',.35));return super().forecast(*args,**kwargs)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'actor.npz';self.model(path)
            c=ReflexController(Strategy(),variant='neural',model_path=path,neural_options=dict(horizon=.55,margin=1.,learned_fire=False))
            try:
                c.latest=packet(Action(1,0,True));reader=Spy();self.assertTrue(c.step(reader,frame()).fire)
                self.assertEqual(reader.horizons,[.55,.55])
            finally:c.close()

    def test_loaded_worker_fire_identity_must_match_controller_identity(self):
        from concurrent.futures import Future
        from tools.official_ai.reflex import ReflexController
        from test_reflex_controller import Reader,packet,snapshot as frame
        class Strategy:
            last={}
            def decide(self,s):return Action()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'actor.npz';self.model(path)
            c=ReflexController(Strategy(),variant='neural',model_path=path,neural_options=dict(horizon=.55,margin=1.,learned_fire=True,fire_model=path))
            try:
                wrong=packet();wrong['meta']['network_fire']=dict(model_sha256='different');done=Future();done.set_result(wrong);c.pending=done
                with self.assertRaises(ValueError):c.step(Reader(),frame())
            finally:c.close()

    def test_calibrated_fire_options_reach_the_tactical_worker(self):
        import torch
        from src.neural.network import make_network,export_numpy
        from tools.official_ai.reflex import _process_search
        with tempfile.TemporaryDirectory() as directory:
            model=make_network()
            with torch.no_grad():
                for p in model.parameters():p.zero_()
                model[4].bias[9]=-1.38629436
            path=Path(directory)/'fire.npz';export_numpy(model,path)
            state=snapshot();state['walls']=[];state['tanks'][1].update(x=5,y=-5);state['now']=10
            def base(this,state):this.last=dict(goal=(5,-5),aim=0,steering=0,decision_ms=0);return Action(1)
            with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base),patch('src.strong.planner.Planner.shot_trial',return_value=dict(loss=False,win=False)):
                result=_process_search(state,0,'neural',str(path),True,{'threshold':.15,'max_distance':24,'pressure_progress':3.2})
            self.assertTrue(result['action'].fire)
            self.assertEqual(result['meta']['network_fire']['threshold'],.15)
            self.assertEqual(result['meta']['weights']['progress'],3.2)

if __name__=='__main__':unittest.main()
