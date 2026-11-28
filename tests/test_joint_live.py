import tempfile
import unittest
import sys
import subprocess
from pathlib import Path
from unittest.mock import patch
from src.arena import Action
from test_neural_data import snapshot


class JointLiveTests(unittest.TestCase):
    def model(self,path,route=None):
        import torch
        from src.neural.joint import make_joint,export_joint
        model=make_joint()
        with torch.no_grad():
            for parameter in model.parameters():parameter.zero_()
            model[4].bias[12]=8
        export_joint(model,path,{'stage':'test','route_model_sha256':route})

    def test_joint_head_is_a_pure_actor_without_planner_or_forecast(self):
        from tools.official_ai.reflex import ReflexController
        class Reader:
            def forecast(self,*args,**kwargs):raise AssertionError('pure physics call')
        with tempfile.TemporaryDirectory() as directory,patch('tools.official_ai.reflex.ProcessPoolExecutor',side_effect=AssertionError('pure worker')):
            path=Path(directory)/'joint.npz';self.model(path)
            controller=ReflexController(variant='pure',model_path=path)
            try:
                self.assertEqual(controller.step(Reader(),snapshot()),Action(1,0,True))
                self.assertFalse(controller.provenance()['physics_shield'])
                self.assertEqual(controller.last['action_mode'],'joint-greedy')
            finally:controller.close()

    def test_reference_local_agent_runs_the_same_joint_actor(self):
        from tools.official_ai.agent_protocol import AgentProcess
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'joint.npz';self.model(path)
            agent=AgentProcess([sys.executable,'-B',str(Path('tools/agents/numpy_agent.py').resolve()),'--model',str(path)],timeout=.2,startup_timeout=3)
            try:self.assertEqual(agent.act(snapshot()),Action(1,0,True))
            finally:agent.close()

    def test_reference_agent_requires_and_loads_the_matching_route(self):
        import numpy as np
        from src.neural.maze_route import LAYERS
        from tools.official_ai.agent_protocol import AgentProcess
        from tools.stream_records import file_identity
        with tempfile.TemporaryDirectory() as directory:
            route=Path(directory)/'route.npz'
            weights={}
            for layer,(output,inputs) in LAYERS.items():
                weights[layer+'.weight']=np.zeros((output,inputs),dtype=np.float32)
                weights[layer+'.bias']=np.zeros(output,dtype=np.float32)
            np.savez(route,**weights)
            checkpoint=route.with_name('joint.npz')
            self.model(checkpoint,file_identity(route)['sha256'])
            command=[sys.executable,'-B',str(Path('tools/agents/numpy_agent.py').resolve()),'--model',str(checkpoint)]
            missing=subprocess.run(command,input=b'',capture_output=True,timeout=3)
            self.assertNotEqual(missing.returncode,0)
            self.assertIn(b'matching learned maze route',missing.stderr)
            agent=AgentProcess([*command,'--maze-route',str(route)],timeout=.2,startup_timeout=3)
            try:self.assertEqual(agent.act(snapshot()),Action(1,0,True))
            finally:agent.close()


if __name__=='__main__':unittest.main()
