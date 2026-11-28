import hashlib
import json
import math
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.arena import Action
from test_neural_data import snapshot
from test_contact_gate import pinned


class OptimizationReviewTests(unittest.TestCase):
    def write_source(self,path,rid):
        state=snapshot();state['round_id']=rid
        row=dict(t=0,snapshot=state,input=dict(effective_action=dict(move=1,turn=0,fire=False)),search={})
        path.write_text(json.dumps(row)+'\n');return path

    def test_empty_trailing_source_does_not_relabel_heldout_geometry_as_training(self):
        from tools.neural_dataset import build_dataset
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);a=self.write_source(base/'a.jsonl','a');b=self.write_source(base/'b.jsonl','b');empty=base/'empty.jsonl';empty.write_text('')
            result=build_dataset([a,b,empty],base/'data.npz',stride=1)
            roles={Path(s['path']).name:s['split'] for s in result['sources']}
            self.assertEqual(roles['b.jsonl'],'validation');self.assertEqual(roles['empty.jsonl'],'excluded-empty')

    def test_same_round_in_an_interrupted_copy_cannot_cross_session_splits(self):
        from tools.neural_dataset import build_dataset
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);a=self.write_source(base/'a.jsonl','a');copy=base/'copy.jsonl';copy.write_bytes(a.read_bytes()+b'{"tail":')
            b=self.write_source(base/'b.jsonl','b')
            with self.assertRaisesRegex(ValueError,'overlapping'):build_dataset([a,copy,b],base/'data.npz',stride=1)
            self.assertFalse((base/'data.npz').exists())

    def test_large_interrupted_records_are_drained_with_a_fixed_memory_ceiling(self):
        from tools.stream_records import iter_records
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'raw.jsonl';path.write_bytes(b'{"id":1}\n'+b'x'*3_000_000+b'\n{"id":2}\n'+b'x'*3_000_000)
            stats={};tracemalloc.start()
            try:rows=list(iter_records(path,stats,max_record_bytes=4096));peak=tracemalloc.get_traced_memory()[1]
            finally:tracemalloc.stop()
            self.assertEqual(rows,[{'id':1},{'id':2}]);self.assertEqual(stats['oversized_lines'],2)
            self.assertLess(peak,512_000)

    def test_three_fire_requests_match_live_down_up_down_semantics(self):
        from src.neural.fast_env import FastArena
        from tools.official_ai.controls import keys_for
        env=FastArena(1,seed=21);env.positions[0]=[[15,20],[45,30]];env.angles[:]=0
        held=set();actual=[]
        for _ in range(3):
            held=keys_for(Action(fire=True),held,-1);actual.append('Space' in held);env.step(np.array([[9,0]]))
        self.assertEqual(actual,[True,False,True]);self.assertEqual(int(env.active[0].sum()),2)

    def test_legacy_trigger_is_available_only_for_historical_replay(self):
        from src.neural.fast_env import FastArena
        env=FastArena(1,seed=21,trigger_mode='legacy-edge');env.positions[0]=[[15,20],[45,30]];env.angles[:]=0
        for _ in range(3):env.step(np.array([[9,0]]))
        self.assertEqual(int(env.active[0].sum()),1)

    def test_navigation_checkpoint_cannot_be_relabelled_pure_by_override(self):
        from src.neural.network import make_network,export_numpy
        from tools.train_neural import train_ppo
        from tools.official_ai.pure_policy import PurePolicy
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);model=base/'legacy.npz';data=base/'data.npz';export_numpy(make_network(),model)
            np.savez(data,x=np.zeros((4,96),dtype='float32'),move=np.zeros(4,dtype='int64'),fire=np.zeros(4,dtype='float32'),split=np.zeros(4),feature_mode=np.array('direct-opponent'))
            with self.assertRaisesRegex(ValueError,'checkpoint feature mode'):
                train_ppo(model,base/'out.npz',data,seconds=0,feature_mode='direct-opponent')
            with self.assertRaisesRegex(ValueError,'feature mode'):PurePolicy(model)

    def test_a_rear_touch_is_not_accepted_as_a_side_pin(self):
        from tools.official_ai.contact_gate import ContactFireGate
        now=[0.];gate=ContactFireGate(clock=lambda:now[0]);state=pinned();state['tanks'][0].update(x=10,y=14.8,angle=0)
        self.assertFalse(gate.check(state));now[0]=.25;self.assertFalse(gate.check(state))

    def test_missing_observation_resets_contact_dwell_even_for_a_short_gap(self):
        from tools.official_ai.reflex import ReflexController
        from test_reflex_controller import Reader
        class Tactical:
            last={}
            def decide(self,state):return Action()
        now=[0.];controller=ReflexController(Tactical(),variant='contact',clock=lambda:now[0]);state=pinned()
        try:
            controller.contact_gate.check(state);now[0]=.25;self.assertTrue(controller.contact_gate.check(state))
            controller.step(Reader(),None);now[0]=.3;self.assertFalse(controller.contact_gate.check(state))
        finally:controller.close()

    def test_contact_fire_is_rechecked_after_blocking_forecasts(self):
        from tools.official_ai.reflex import ReflexController
        from test_reflex_controller import Reader,packet
        class Tactical:
            last={}
            def decide(self,state):return Action()
        class MovingReader(Reader):
            def read(self):
                state=pinned();state['round_id']='r';state['tanks'][0]['x']=25;return state
        now=[0.];controller=ReflexController(Tactical(),variant='contact',clock=lambda:now[0]);state=pinned();state['round_id']='r'
        try:
            controller.contact_gate.check(state);now[0]=.25;self.assertTrue(controller.contact_gate.check(state))
            controller.latest=packet(Action(0,0,True));controller.latest.update(stamp=.25,angle=-math.pi/2)
            self.assertFalse(controller.step(MovingReader(),state).fire)
        finally:controller.close()

    def test_replay_cli_works_without_inherited_python_path(self):
        script=Path('tools/official_ai/replay_export.py').resolve()
        with tempfile.TemporaryDirectory() as directory:
            result=subprocess.run([sys.executable,'-E','-B',str(script),'--help'],cwd=directory,capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
