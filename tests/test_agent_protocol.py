import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from src.arena import Action
from test_neural_data import snapshot


class AgentProtocolTests(unittest.TestCase):
    def script(self,directory,reply):
        path=Path(directory)/'agent.py'
        path.write_text('import sys,json,time\nfor line in sys.stdin:\n r=json.loads(line)\n if r["type"]=="hello":\n  print(json.dumps({"protocol":"tta-agent-v1","type":"hello","name":"fixture","version":"1"}),flush=True)\n else:\n'+reply,encoding='utf8')
        return [sys.executable,'-u','-B',str(path)]

    def test_real_local_agent_returns_actions_bound_to_request_and_round(self):
        from tools.official_ai.agent_protocol import AgentProcess
        reply='  print(json.dumps({"protocol":"tta-agent-v1","type":"action","seq":r["seq"],"round_id":r["round_id"],"action":{"move":1,"turn":-1,"fire":True}}),flush=True)\n'
        with tempfile.TemporaryDirectory() as directory:
            agent=AgentProcess(self.script(directory,reply),timeout=.3,startup_timeout=3)
            try:
                self.assertEqual(agent.act(snapshot()),Action(1,-1,True));self.assertEqual(agent.last['status'],'ok')
            finally:agent.close()
            self.assertIsNotNone(agent.process.poll())

    def test_stale_round_or_invalid_action_releases_instead_of_reusing_output(self):
        from tools.official_ai.agent_protocol import AgentProcess
        with tempfile.TemporaryDirectory() as directory:
            for bad in ('wrong-round','boolean-move'):
                rid='"old"' if bad=='wrong-round' else 'r["round_id"]';move='True' if bad=='boolean-move' else '1'
                reply=f'  print(json.dumps({{"protocol":"tta-agent-v1","type":"action","seq":r["seq"],"round_id":{rid},"action":{{"move":{move},"turn":0,"fire":True}}}}),flush=True)\n'
                agent=AgentProcess(self.script(directory,reply),timeout=.3,startup_timeout=3)
                try:
                    self.assertEqual(agent.act(snapshot()),Action());self.assertEqual(agent.last['status'],'invalid_response')
                    self.assertEqual(agent.act(snapshot()),Action())
                finally:agent.close()

    def test_hung_model_cannot_block_controls_past_its_budget(self):
        from tools.official_ai.agent_protocol import AgentProcess
        with tempfile.TemporaryDirectory() as directory:
            agent=AgentProcess(self.script(directory,'  time.sleep(10)\n'),timeout=.05,startup_timeout=3)
            started=time.monotonic()
            try:
                self.assertEqual(agent.act(snapshot()),Action());self.assertEqual(agent.last['status'],'timeout')
                self.assertLess(time.monotonic()-started,1.5);self.assertIsNotNone(agent.process.poll())
            finally:agent.close()

    def test_oversized_output_is_bounded_and_the_owned_agent_is_stopped(self):
        from tools.official_ai.agent_protocol import AgentProcess
        with tempfile.TemporaryDirectory() as directory:
            agent=AgentProcess(self.script(directory,'  print("x"*70000,flush=True)\n'),timeout=.3,startup_timeout=3)
            try:
                self.assertEqual(agent.act(snapshot()),Action());self.assertEqual(agent.last['status'],'invalid_response')
                self.assertIsNotNone(agent.process.poll())
            finally:agent.close()

    def test_an_agent_that_stops_reading_cannot_block_a_large_observation_write(self):
        from tools.official_ai.agent_protocol import AgentProcess
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'not-reading.py'
            path.write_text('import sys,json,time\njson.loads(sys.stdin.readline())\nprint(json.dumps({"protocol":"tta-agent-v1","type":"hello","name":"blocked","version":"1"}),flush=True)\ntime.sleep(10)\n')
            agent=AgentProcess([sys.executable,'-u','-B',str(path)],timeout=.05,startup_timeout=3)
            state=snapshot();state['padding']='x'*200000;started=time.monotonic()
            try:
                self.assertEqual(agent.act(state),Action());self.assertEqual(agent.last['status'],'timeout')
                self.assertLess(time.monotonic()-started,1.5);self.assertIsNotNone(agent.process.poll())
            finally:agent.close()

    def test_missing_round_and_oversized_observations_are_rejected_before_sending(self):
        from tools.official_ai.agent_protocol import AgentProcess
        reply='  print(json.dumps({"protocol":"tta-agent-v1","type":"action","seq":r["seq"],"round_id":r.get("round_id"),"action":{"move":1,"turn":0,"fire":True}}),flush=True)\n'
        with tempfile.TemporaryDirectory() as directory:
            for change in ('missing-round','oversized'):
                agent=AgentProcess(self.script(directory,reply),timeout=.3,startup_timeout=3);state=snapshot()
                if change=='missing-round':state.pop('round_id')
                else:state['padding']='x'*2_000_000
                try:
                    self.assertEqual(agent.act(state),Action());self.assertEqual(agent.last['status'],'invalid_observation')
                    self.assertEqual(agent.act(snapshot()),Action(1,0,True))
                finally:agent.close()


if __name__=='__main__':unittest.main()
