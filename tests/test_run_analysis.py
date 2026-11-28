import json
import tempfile
import unittest
from pathlib import Path
from test_neural_data import snapshot


class RunAnalysisTests(unittest.TestCase):
    def test_analysis_counts_executed_inputs_and_flags_unapproved_contact_fire(self):
        from tools.official_ai.analyze_run import analyze
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'observations.jsonl';state=snapshot();state['scores']=[]
            first=dict(t=1,snapshot=state,action=dict(move=0,turn=0,fire=True),input=dict(effective_action=dict(move=0,turn=0,fire=False)),search=dict(variant='contact',contact_fire={'approved':False}))
            second=dict(first,t=2,input=dict(effective_action=dict(move=0,turn=0,fire=True)))
            path.write_text(json.dumps(first)+'\n'+json.dumps(second)+'\n{"partial":',encoding='utf8')
            result=analyze(path)
            self.assertEqual(result['actual_fire_frames'],1);self.assertEqual(result['contact_unapproved_fire_frames'],1)
            self.assertEqual(result['partial_lines'],1);self.assertEqual(result['combat_frames'],2)
            self.assertEqual(len(result['source']['sha256']),64)


if __name__=='__main__':unittest.main()
