from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional Torch training dependency is unavailable')
class LeaguePpoActorTests(unittest.TestCase):
    def test_joint_actor_preserves_loaded_logits_and_inference_schema(self):
        from src.neural.joint import export_joint, make_joint
        from src.neural.loading import load_actor
        from src.neural.ppo_actor import LeagueActor

        with TemporaryDirectory() as directory:
            initial = Path(directory) / 'initial.npz'
            out = Path(directory) / 'out.npz'
            export_joint(make_joint(), initial, {'route_model_sha256': 'learned-route'})
            actor = LeagueActor(initial)
            batch = torch.zeros((4, 96))
            logits, value = actor(batch)
            np.testing.assert_allclose(logits.detach().numpy(), load_actor(initial).predict(batch.numpy()), atol=1e-6)
            self.assertEqual(tuple(value.shape), (4,))
            actor.export(out, {'route_model_sha256': 'learned-route'})
            saved = load_actor(out)
            np.testing.assert_allclose(saved.predict(batch.numpy()), logits.detach().numpy(), atol=1e-6)
            self.assertEqual(saved.metadata['action_mode'], 'joint-greedy')
            self.assertEqual(saved.metadata['route_model_sha256'], 'learned-route')

    def test_legacy_split_distribution_keeps_movement_and_trigger_marginals(self):
        from src.neural.ppo_actor import split_action_logits

        legacy = torch.linspace(-2, 2, 22).reshape(2, 11)
        joint = split_action_logits(legacy).softmax(-1)
        torch.testing.assert_close(joint[:, :9] + joint[:, 9:], legacy[:, :9].softmax(-1))
        torch.testing.assert_close(joint[:, 9:].sum(-1), legacy[:, 9].sigmoid())

    def test_decisive_reward_prefers_quick_wins_without_encouraging_delayed_losses(self):
        from src.neural.objectives import decisive_reward

        reward = decisive_reward(np.zeros(7), np.zeros(7), [1, 1, -1, -1, 0, 0, 0],
                                 [True] * 6 + [False], [False] * 5 + [True, False],
                                 [5, 35, 5, 35, 5, 40, 5], 40, [
                                     {'arena': 6, 'shooter': 0, 'victim': 1},
                                     {'arena': 5, 'shooter': 1, 'victim': 1},
                                 ])
        self.assertGreater(reward[0], reward[1])
        self.assertEqual(reward[2], reward[3])
        self.assertGreater(reward[4], reward[5])
        self.assertLess(reward[5], 0)
        self.assertGreater(reward[6], 0)


if __name__ == '__main__':
    unittest.main()
