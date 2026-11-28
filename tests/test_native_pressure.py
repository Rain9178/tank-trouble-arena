import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.arena import Action
from test_neural_data import snapshot
import test_neural_pressure as fixture
import time


class NativePressureTests(unittest.TestCase):
    def test_native_worker_proposal_still_requires_actual_owner_prefire_survival(self):
        from tools.official_ai.reflex import _process_search,ReflexController
        from test_reflex_controller import Reader
        class UnsafeShot(Reader):
            round_id='r1'
            def forecast(self,*args,**kwargs):
                result=super().forecast(*args,**kwargs)
                if kwargs.get('own_fire'):
                    for prediction in result['predictions']:prediction['dead']=True
                return result
        class Dummy:
            last={}
            def decide(self,state):return Action()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.npz';fixture.NeuralPressureTests().model(path)
            state=snapshot();state['walls']=[];state['tanks'][1].update(x=5,y=-5);state['now']=10
            options=dict(proposal_gate='native',threshold=.15,max_distance=12,pressure_progress=3.5)
            def base(this,state):this.last={'goal':(5,-5),'steering':0};return Action(1)
            with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base):packet=_process_search(state,time.monotonic(),'neural',str(path),True,options)
            self.assertTrue(packet['action'].fire);self.assertTrue(packet['meta']['network_fire']['native_shield_required'])
            controller=ReflexController(Dummy(),variant='neural',model_path=path,neural_blend=0,neural_options=dict(fire_model=path,learned_fire=True,fire_options=options))
            try:
                controller.latest=packet;reader=UnsafeShot()
                self.assertFalse(controller.step(reader,state).fire)
                self.assertTrue(any(call['own_fire'] for call in reader.calls))
            finally:controller.close()

    def test_close_aligned_learned_proposal_defers_safety_to_native_owner(self):
        from tools.official_ai.native_pressure import NativePressureTactics
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.npz';fixture.NeuralPressureTests().model(path)
            bot=NativePressureTactics(path,threshold=.15,max_distance=12)
            state=snapshot();state['walls']=[];state['tanks'][1].update(x=5,y=-5);state['now']=10
            def base(this,state):this.last={'goal':(5,-5),'steering':0};return Action(1)
            with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base),patch.object(bot.planner,'shot_trial',side_effect=AssertionError('old Python veto')):
                action=bot.decide(state)
            self.assertTrue(action.fire);self.assertTrue(bot.last['network_fire']['native_shield_required'])
            self.assertEqual(bot.last['network_fire']['approval_scope'],'proposal only')

    def test_distant_or_unaligned_frames_do_not_propose_pressure_shots(self):
        from tools.official_ai.native_pressure import NativePressureTactics
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.npz';fixture.NeuralPressureTests().model(path)
            bot=NativePressureTactics(path)
            def base(this,state):this.last={};return Action(1)
            for x,y in ((5,-20),(12,5)):
                state=snapshot();state['walls']=[];state['tanks'][1].update(x=x,y=y);state['now']=10
                with patch('tools.official_ai.strong_policy.StrongPolicy.decide',base):self.assertFalse(bot.decide(state).fire)


if __name__=='__main__':unittest.main()
