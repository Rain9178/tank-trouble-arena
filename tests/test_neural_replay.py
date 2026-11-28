import json
import tempfile
import unittest
from pathlib import Path


class NeuralReplayTests(unittest.TestCase):
    def test_simulation_replay_is_explicitly_labeled_and_inputs_reproduce_it(self):
        from tools.evaluate_neural_sim import record_example,verify_example
        from tools.official_ai.replay_export import export
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'episode.json';record_example(path,seed=123,steps=15)
            self.assertTrue(verify_example(path))
            rows=Path(d)/'observations.jsonl';export(rows,Path(d)/'replay.html')
            html=(Path(d)/'replay.html').read_text(encoding='utf8')
            self.assertIn('近似训练环境',html)
            self.assertNotIn('灰色：Laika',html)
            obj=json.loads(path.read_text());obj['actions'][2][0]=3
            path.write_text(json.dumps(obj));self.assertFalse(verify_example(path))

if __name__=='__main__':unittest.main()
