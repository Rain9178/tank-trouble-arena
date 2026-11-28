import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from test_neural_data import snapshot


class StreamRecordTests(unittest.TestCase):
    def test_dataset_keeps_labels_without_whole_log_reads(self):
        from tools.neural_dataset import build_dataset
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i in range(2):
                path=Path(directory)/str(i)/'observations.jsonl';path.parent.mkdir()
                state=snapshot();state['round_id']=str(i)
                row=dict(snapshot=state,input=dict(effective_action=dict(move=-1,turn=1,fire=True)),search={})
                path.write_text(json.dumps(row)+'\n',encoding='utf8');paths.append(path)
            original=Path.read_bytes
            def bounded(path):
                if path in paths:raise AssertionError('whole raw log allocation')
                return original(path)
            with patch.object(Path,'read_bytes',bounded):
                result=build_dataset(paths,Path(directory)/'data.npz',stride=1)
            self.assertEqual(result['train_rows'],1);self.assertEqual(result['validation_rows'],1)
            with np.load(Path(directory)/'data.npz',allow_pickle=False) as data:
                self.assertEqual(data['move'].tolist(),[8,8]);self.assertEqual(data['fire'].tolist(),[1,1])

    def test_replay_skips_partial_tail_and_keeps_forecasts_out_of_display_payload(self):
        from tools.official_ai.replay_export import export
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'raw.jsonl';destination=Path(directory)/'replay.html'
            state=snapshot();state['scores']=[]
            row=dict(t=1,snapshot=state,action=dict(move=1,turn=0,fire=False),search=dict(mode='seek',physics_oracle={'large_diagnostic_only':'forecast-marker'}))
            source.write_text(json.dumps(row)+'\n'+json.dumps(dict(row,t=2))+'\n{"interrupted":',encoding='utf8')
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            original=Path.read_text
            def bounded(path,*args,**kwargs):
                if path==source:raise AssertionError('whole raw log allocation')
                return original(path,*args,**kwargs)
            with patch.object(Path,'read_text',bounded):self.assertEqual(export(source,destination),2)
            html=destination.read_text(encoding='utf8')
            self.assertIn('"mode":"seek"',html);self.assertNotIn('forecast-marker',html)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),before)

    def test_layout_extraction_verifies_identity_without_whole_log_allocation(self):
        from tools.train_neural import training_layouts
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'raw.jsonl';data=Path(directory)/'data.npz'
            raw=(json.dumps(dict(snapshot=snapshot()))+'\n').encode();path.write_bytes(raw)
            data.with_suffix('.json').write_text(json.dumps(dict(sources=[dict(path=str(path),split='train',sha256=hashlib.sha256(raw).hexdigest())])))
            original=Path.read_bytes
            def bounded(p):
                if p==path:raise AssertionError('whole raw log allocation')
                return original(p)
            with patch.object(Path,'read_bytes',bounded):self.assertEqual(len(training_layouts(data)),7)

    def test_display_replay_samples_long_logs_and_retains_the_last_observation(self):
        from tools.official_ai.replay_export import export
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'raw.jsonl';destination=Path(directory)/'replay.html';state=snapshot();state['scores']=[]
            source.write_text(''.join(json.dumps(dict(t=i*.05,snapshot=state,action=dict(move=0,turn=0,fire=False)))+'\n' for i in range(10)),encoding='utf8')
            self.assertEqual(export(source,destination),4)
            self.assertIn('"t":0.45',destination.read_text(encoding='utf8'))

    def test_display_replay_shares_unchanged_walls_and_preserves_a_layout_change(self):
        from tools.official_ai.replay_export import export
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'raw.jsonl'
            destination = Path(directory) / 'replay.html'
            state = snapshot()
            first_walls = [[[-1, -1], [0, -1], [0, 5], [-1, 5]]]
            new_walls = [[[10, 10], [11, 10], [11, 15], [10, 15]]]
            frames = [dict(t=i, snapshot=dict(state, walls=walls), action=dict(move=0, turn=0, fire=False))
                      for i, walls in enumerate((first_walls, first_walls, new_walls, new_walls, []))]
            source.write_text(''.join(json.dumps(row) + '\n' for row in frames), encoding='utf8')
            self.assertEqual(export(source, destination), len(frames))
            code = destination.read_text(encoding='utf8')
            serialized_rows, _ = json.JSONDecoder().raw_decode(code.split('const rows=', 1)[1])
            self.assertEqual([row['snapshot']['walls'] for row in serialized_rows],
                             [first_walls, 0, new_walls, 0, []])

    def test_memory_guard_yields_below_budget_and_fails_closed(self):
        from tools.resource_budget import ResourceBudget
        high=ResourceBudget(query=lambda:dict(total_bytes=16*2**30,free_bytes=4*2**30))
        low=ResourceBudget(query=lambda:dict(total_bytes=16*2**30,free_bytes=2*2**30))
        unavailable=ResourceBudget(query=lambda:(_ for _ in ()).throw(OSError('unavailable')))
        self.assertTrue(high());self.assertFalse(low());self.assertFalse(unavailable())
        self.assertEqual(low.evidence['reason'],'low_memory')

    def test_live_resource_gate_yields_for_memory_even_without_fighting_workers(self):
        from types import SimpleNamespace
        from tools.fighting_idle import FightingIdle
        from tools.resource_budget import ResourceBudget
        low=ResourceBudget(query=lambda:dict(total_bytes=16*2**30,free_bytes=2*2**30))
        with patch('tools.fighting_idle.subprocess.run',return_value=SimpleNamespace(stdout='0')):
            gate=FightingIdle(memory_check=low);self.assertFalse(gate())
            self.assertEqual(gate.evidence['memory']['reason'],'low_memory')

    def test_replay_deadline_is_checked_even_when_repeated_timestamps_are_sampled_out(self):
        from tools.official_ai.replay_export import export
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'raw.jsonl';destination=Path(directory)/'replay.html';state=snapshot();state['scores']=[]
            row=dict(t=0,snapshot=state,action=dict(move=0,turn=0,fire=False))
            source.write_text((json.dumps(row)+'\n')*1000,encoding='utf8')
            class Budget:
                calls=0
                def check(self):
                    self.calls+=1
                    if self.calls>=3:raise TimeoutError('deadline')
            with self.assertRaises(TimeoutError):export(source,destination,budget=Budget())
            self.assertFalse(destination.exists())


if __name__=='__main__':unittest.main()
