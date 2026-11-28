import unittest
from tools.official_ai.candidate_identity import describe


class CandidateIdentityTests(unittest.TestCase):
    def sources(self):
        names=['src/arena.py','src/botgeom.py','configs/strong-ai.json','src/strong/model.py','src/strong/planner.py',
               'src/neural/features.py','src/neural/network.py']
        names+=['tools/official_ai/'+name for name in ('reflex.py','controls.py','observation.py','state_bridge.js','strong_policy.py','oracle.py','physics_bridge.js','neural_policy.py','neural_tactics.py')]
        return {name:str(index) for index,name in enumerate(names)}

    def test_auxiliary_model_and_oracle_content_are_part_of_the_candidate(self):
        sources=self.sources();controller=dict(model_sha256='movement',auxiliary_fire_sha256='fire1',forecast_horizon=.35,fire_options={})
        first=describe('neural',controller,'config',sources)['candidate_id']
        self.assertNotEqual(first,describe('neural',dict(controller,auxiliary_fire_sha256='fire2'),'config',sources)['candidate_id'])
        changed=dict(sources);changed['tools/official_ai/oracle.py']='changed'
        self.assertNotEqual(first,describe('neural',controller,'config',changed)['candidate_id'])
        sources.pop('tools/official_ai/oracle.py')
        with self.assertRaises(ValueError):describe('neural',controller,'config',sources)


if __name__=='__main__':unittest.main()
