import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from test_neural_data import snapshot


class ActiveTrainingTests(unittest.TestCase):
    def test_pure_simulator_observations_do_not_expose_rule_waypoints(self):
        from src.neural.fast_env import FastArena
        from src.neural.features import encode
        env=FastArena(2,seed=27,feature_mode='direct-opponent')
        env.nav_goal[:]=[[-500,-500],[-500,-500]]
        for side in (0,1):
            for index in range(2):
                np.testing.assert_allclose(env.observe(side)[index],encode(env.snapshot(index,side)),atol=1e-5)
        env.alive[0,1]=False
        np.testing.assert_allclose(env.observe(0)[0],encode(env.snapshot(0,0)),atol=1e-5)

    def test_pure_teacher_encoding_ignores_recorded_rule_goal(self):
        from tools.neural_dataset import build_dataset
        with tempfile.TemporaryDirectory() as directory:
            paths=[]
            for i in range(2):
                state=snapshot();state['round_id']=str(i)
                row=dict(snapshot=state,input=dict(effective_action=dict(move=1,turn=1,fire=False)),search=dict(goal=[5,15],steering=3.14))
                path=Path(directory)/str(i)/'raw.jsonl';path.parent.mkdir();path.write_text(json.dumps(row)+'\n');paths.append(path)
            out=Path(directory)/'pure.npz';build_dataset(paths,out,stride=1,feature_mode='direct-opponent')
            with np.load(out,allow_pickle=False) as data:
                np.testing.assert_allclose(data['x'][:,92:],[[.25,0,1,0],[.25,0,1,0]],atol=1e-6)
                self.assertEqual(str(data['feature_mode']),'direct-opponent')

    def test_active_reward_keeps_losses_negative_and_prefers_a_faster_win(self):
        from src.neural.objectives import active_reward
        before=np.array([-.3,-.3,0.,0.]);after=np.zeros(4);base=np.array([-1.,1.,1.,1.])
        result=active_reward(before,after,base,np.ones(4,dtype=bool),np.array([5.,5.,5.,30.]),40)
        self.assertLess(result[0],0);self.assertGreater(result[1],1);self.assertGreater(result[2],result[3])

    def test_progress_shaping_cannot_pay_for_a_closed_navigation_loop(self):
        from src.neural.objectives import active_reward
        first=active_reward(np.array([-.1]),np.array([-.2]),np.zeros(1),np.zeros(1,dtype=bool),np.array([1.]),40,gamma=1)
        second=active_reward(np.array([-.2]),np.array([-.1]),np.zeros(1),np.zeros(1,dtype=bool),np.array([2.]),40,gamma=1)
        self.assertAlmostEqual(float(first[0]+second[0]),0,places=6)

    def test_training_rejects_mixing_pure_and_navigation_dataset_semantics(self):
        from tools.train_neural import train_ppo
        from src.neural.network import make_network,export_numpy
        with tempfile.TemporaryDirectory() as directory:
            initial=Path(directory)/'initial.npz';out=Path(directory)/'out.npz';data=Path(directory)/'data.npz'
            export_numpy(make_network(),initial,dict(feature_mode='direct-opponent'))
            np.savez(data,x=np.zeros((4,96),dtype='float32'),move=np.zeros(4,dtype='int64'),fire=np.zeros(4,dtype='float32'),split=np.zeros(4),feature_mode=np.array('navigation'))
            with self.assertRaisesRegex(ValueError,'feature mode'):
                train_ppo(initial,out,data,seconds=0,feature_mode='direct-opponent',reward_version='active-v1')



if __name__=='__main__':unittest.main()
