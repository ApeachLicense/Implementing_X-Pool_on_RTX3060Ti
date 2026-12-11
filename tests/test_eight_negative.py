"""CPU regression checks for the confidence-weighted CLIP loss."""
import copy
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from modules.grad_cache import grad_cache_backward
from modules.loss import CLIPLoss, ConfidenceNegativeCLIPLoss, paired_loss
from modules.metrics import sim_matrix_training
from tests.test_second_experiment import TinyModel, make_batch


class NegativeWeightingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.loss = ConfidenceNegativeCLIPLoss()
        self.data = {'video_id': ['a', 'a', 'b', 'c']}
        self.relevance = torch.tensor([[.4, .9, .6, .5], [.8, .7, .6, .5],
                                       [.3, .7, .7, .1], [.1, .2, .3, .8]], requires_grad=True)

    def test_one_cross_video_pair_and_no_teacher_gradient(self):
        sims = torch.rand(4, 4, requires_grad=True)
        scale = torch.tensor(2.0, requires_grad=True)
        expected_weights = torch.ones_like(sims)
        expected_weights[0, 2] = expected_weights[2, 1] = .75
        with patch('modules.loss.batch_relevance', return_value=self.relevance):
            actual_weights = self.loss.weights(sims, self.data)
            actual = paired_loss(self.loss, sims, scale, self.data)
            audit = self.loss.audit_gradient(sims, scale, self.data)
        self.assertTrue(torch.equal(actual_weights, expected_weights))
        logits = sims * scale.exp() + expected_weights.log()
        labels = torch.arange(len(sims))
        expected = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        torch.testing.assert_allclose(actual, expected)
        actual_gradient, _, teacher_gradient = torch.autograd.grad(
            actual, (sims, scale, self.relevance), allow_unused=True)
        original_gradient, = torch.autograd.grad(CLIPLoss()(sims, scale), (sims,))
        self.assertIsNone(teacher_gradient)
        selected = expected_weights < 1
        self.assertTrue(bool((actual_gradient[selected] < original_gradient[selected]).all()))
        self.assertAlmostEqual(audit['mean_gradient_reduction'],
                               float((original_gradient - actual_gradient)[selected].mean()), places=6)

    def test_gradcache_matches_full_weighted_batch(self):
        full = TinyModel().train()
        cached = copy.deepcopy(full)
        batch = make_batch(4)
        batch.update(self.data)
        with patch('modules.loss.batch_relevance', return_value=self.relevance):
            torch.manual_seed(2026)
            text, pooled = full(batch)
            sims = sim_matrix_training(text, pooled, 'transformer')
            loss = paired_loss(self.loss, sims, full.clip.logit_scale, batch)
            self.assertGreater(float(CLIPLoss()(sims, full.clip.logit_scale)), float(loss))
            loss.backward()
            torch.manual_seed(2026)
            report = grad_cache_backward(cached, self.loss, batch, 3, 'transformer', device='cpu')
        torch.testing.assert_allclose(report['loss'], loss.detach())
        for (name, parameter), other in zip(cached.named_parameters(), full.parameters()):
            torch.testing.assert_allclose(parameter.grad, other.grad, atol=1e-6, rtol=1e-5, msg=name)
