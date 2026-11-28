import unittest


class DistillObjectiveTests(unittest.TestCase):
    def test_active_risk_loss_does_not_reward_only_the_known_safe_nonturn_actions(self):
        from tools.distill_objectives import risk_loss
        import torch
        scores=torch.zeros((1,3),requires_grad=True);risk=torch.tensor([[0.,float('nan'),0.]])
        risk_loss(scores,risk,'active-v2').backward()
        self.assertEqual(scores.grad.abs().sum().item(),0)
        scores=torch.zeros((1,3),requires_grad=True);risk=torch.tensor([[1.,float('nan'),0.]])
        risk_loss(scores,risk,'active-v2').backward()
        self.assertGreater(scores.grad[0,0].item(),0);self.assertEqual(scores.grad[0,1:].abs().sum().item(),0)


if __name__=='__main__':unittest.main()
