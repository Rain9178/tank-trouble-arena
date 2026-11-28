import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from src.arena import Action
from test_neural_data import snapshot


class ExternalLiveTests(unittest.TestCase):
    def test_oversized_frame_recovers_and_success_records_request_identity(self):
        from tools.official_ai.external_policy import ExternalPolicy
        with tempfile.TemporaryDirectory() as directory:
            policy=ExternalPolicy(self.config(directory,delay=0))
            try:
                large=snapshot();large['extra']='x'*(1024*1024+1)
                policy.step(None,large);policy.pending.result(timeout=1)
                policy.step(None,snapshot());policy.pending.result(timeout=1)
                action=policy.step(None,snapshot())
                self.assertEqual(action,Action(1,0,True));self.assertIsNone(policy.failure)
                self.assertGreater(policy.last['external']['seq'],0)
                self.assertEqual(policy.last['external']['round_id'],snapshot()['round_id'])
            finally:policy.close()

    def test_live_budget_cannot_exceed_action_freshness_contract(self):
        from tools.official_ai.external_policy import ExternalPolicy
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'200'):
                ExternalPolicy(self.config(directory,delay=.3,timeout_ms=500))

    def test_expired_packet_is_explicitly_reported_and_neutral(self):
        from tools.official_ai.external_policy import ExternalPolicy
        clock=[10.0]
        with tempfile.TemporaryDirectory() as directory:
            policy=ExternalPolicy(self.config(directory,delay=0),clock=lambda:clock[0])
            try:
                policy.step(None,snapshot());policy.pending.result(timeout=1);clock[0]+=.3
                self.assertEqual(policy.step(None,snapshot()),Action())
                self.assertEqual(policy.last['external']['status'],'stale_response')
                self.assertTrue(policy.last['suspended'])
            finally:policy.close()

    def config(self,directory,delay=.08,timeout_ms=200):
        base=Path(directory);script=base/'agent.py'
        script.write_text('import sys,json,time\nfor line in sys.stdin:\n r=json.loads(line)\n if r["type"]=="hello":\n  print(json.dumps({"protocol":"tta-agent-v1","type":"hello","name":"local-test","version":"1"}),flush=True)\n else:\n  time.sleep('+str(delay)+')\n  print(json.dumps({"protocol":"tta-agent-v1","type":"action","seq":r["seq"],"round_id":r["round_id"],"action":{"move":1,"turn":0,"fire":True}}),flush=True)\n')
        path=base/'config.json';path.write_text(json.dumps(dict(command=[sys.executable,'-u','-B',str(script)],timeout_ms=timeout_ms)))
        return path

    def test_external_model_is_asynchronous_and_never_calls_rule_worker_or_oracle(self):
        from tools.official_ai.reflex import ReflexController
        class NoOracle:
            def forecast(self,*args,**kwargs):raise AssertionError('external actor used oracle')
        with tempfile.TemporaryDirectory() as directory,patch('tools.official_ai.reflex.ProcessPoolExecutor',side_effect=AssertionError('rule worker started')):
            controller=ReflexController(variant='external',neural_options={'agent_config':self.config(directory)})
            try:
                started=time.monotonic();self.assertEqual(controller.step(NoOracle(),snapshot()),Action())
                self.assertLess(time.monotonic()-started,.04)
                controller.external.pending.result(timeout=1)
                action=controller.step(NoOracle(),snapshot());self.assertEqual(action,Action(1,0,True))
                self.assertFalse(controller.provenance()['physics_shield']);self.assertEqual(controller.last['variant'],'external')
                self.assertIsNone(controller.provenance()['model_sha256'])
            finally:controller.close()

    def test_response_for_old_round_is_discarded_before_keyboard_dispatch(self):
        from tools.official_ai.reflex import ReflexController
        with tempfile.TemporaryDirectory() as directory:
            controller=ReflexController(variant='external',neural_options={'agent_config':self.config(directory)})
            try:
                controller.step(None,snapshot());controller.external.pending.result(timeout=1)
                state=snapshot();state['round_id']='next-round'
                self.assertEqual(controller.step(None,state),Action())
                controller.external.pending.result(timeout=1)
                self.assertEqual(controller.step(None,state),Action(1,0,True))
            finally:controller.close()

    def test_timed_out_agent_stops_input_without_blocking_observation_owner(self):
        from tools.official_ai.reflex import ReflexController
        with tempfile.TemporaryDirectory() as directory:
            controller=ReflexController(variant='external',neural_options={'agent_config':self.config(directory,delay=1,timeout_ms=50)})
            try:
                controller.step(None,snapshot());controller.external.pending.result(timeout=1)
                self.assertEqual(controller.step(None,snapshot()),Action())
                self.assertEqual(controller.last['external']['status'],'timeout');self.assertTrue(controller.last['suspended'])
            finally:controller.close()


if __name__=='__main__':unittest.main()
