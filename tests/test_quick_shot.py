import unittest
from copy import deepcopy
from src.arena import Action
from test_neural_data import snapshot


def certificate():
    p=dict(move=1,turn=0,dead=False,killed=['b'],hypotheses=[dict(enemy_fired=False,dead=False,killed=['b']),dict(enemy_fired=True,dead=False,killed=['b'])])
    return dict(version='index-YEK2KFUM.js',round_id='r1',live_unchanged=True,test_only=False,own_shot_tested=True,forecast_scenarios=2,predictions=[p])


class QuickShotTests(unittest.TestCase):
    def test_short_kill_requires_every_hypothesis_and_no_own_death(self):
        from tools.official_ai.quick_shot import certified_kill
        self.assertTrue(certified_kill(certificate(),snapshot(),Action(1)))
        for change in ('one_enemy_survives','own_dies','test_only','wrong_round','wrong_action','not_fired'):
            r=certificate()
            if change=='one_enemy_survives':r['predictions'][0]['hypotheses'][1]['killed']=[]
            if change=='own_dies':r['predictions'][0]['dead']=True
            if change=='test_only':r['test_only']=True
            if change=='wrong_round':r['round_id']='older'
            if change=='wrong_action':r['predictions'][0]['move']=-1
            if change=='not_fired':r['own_shot_tested']=False
            self.assertFalse(certified_kill(r,snapshot(),Action(1)),change)

    def test_probe_never_changes_movement_without_sending_the_tested_shot(self):
        from tools.official_ai.quick_shot import probe_kill
        class Reader:
            def __init__(self,valid):self.valid=valid;self.calls=[]
            def forecast(self,own,actions,goal=None,**kwargs):
                self.calls.append((actions,kwargs));r=certificate();r['predictions'][0].update(move=actions[0]['move'],turn=actions[0]['turn'])
                if not self.valid:r['predictions'][0]['hypotheses'][0]['killed']=[]
                return r
        s=snapshot();s['walls']=[];s['tanks'][1].update(x=5,y=-5)
        choices=[dict(move=1,turn=0,turn_seconds=0)]
        r=Reader(True);a,proof,info=probe_kill(r,s,Action(1),choices,None,.55,.8)
        self.assertEqual(a,Action(1,0,True));self.assertTrue(proof['own_shot_tested']);self.assertTrue(r.calls[0][1]['own_fire'])
        r=Reader(False);a,proof,info=probe_kill(r,s,Action(1),choices,None,.55,.8)
        self.assertEqual(a,Action(1));self.assertIsNone(proof)
        r=Reader(True);a,proof,info=probe_kill(r,s,Action(1),choices,None,.55,.8,held={'Space'})
        self.assertFalse(r.calls);self.assertFalse(a.fire)

if __name__=='__main__':unittest.main()
