import unittest
from types import SimpleNamespace

import torch

from modules.adaptive_attention import AdaptiveFrameSoftmax, entropy_by_pair, lower_third
from modules.transformer import Transformer


class AdaptiveTests(unittest.TestCase):
    def test_threshold_and_ties(self):
        ent = torch.tensor([[.8,.1],[.3,.1],[.4,.6],[.7,.1]])
        expected = torch.tensor([[False,True],[True,True],[True,False],[False,True]])
        self.assertTrue(torch.equal(lower_third(ent), expected))
        with self.assertRaises(ValueError):
            lower_third(torch.tensor([[float('nan')]]))

    def test_permutations_and_independent_queries(self):
        x = torch.randn(7, 1, 12, 5, generator=torch.Generator().manual_seed(24))
        rule = AdaptiveFrameSoftmax(7).eval()
        w = rule(x)
        self.assertTrue(torch.equal(rule.sharp.sum(0), torch.full((5,), 3)))
        torch.testing.assert_allclose(w.sum(2), torch.ones(7, 1, 5))
        perm = torch.tensor([2, 6, 1, 3, 0, 5, 4])
        torch.testing.assert_allclose(rule(x[perm].flip(3)), w[perm].flip(3))
        torch.testing.assert_allclose(rule(x[:, :, :, 2:3]), w[:, :, :, 2:3])
        self.assertTrue(torch.all(rule.adaptive_entropy[rule.sharp] <= rule.baseline_entropy[rule.sharp]+1e-6))

    def test_full_pooling_matches_fixed_cell_by_cell(self):
        torch.manual_seed(24)
        pool = Transformer(SimpleNamespace(num_mha_heads=1, embed_dim=8, transformer_dropout=.3)).eval()
        text, frames = torch.randn(4, 8), torch.randn(8, 12, 8)
        pool.cross_attn.set_eval_temperature(.5)
        sharp = pool(text, frames)
        pool.cross_attn.set_eval_temperature(2.)
        diffuse = pool(text, frames)
        pool.cross_attn.set_eval_temperature(1.)
        rule = AdaptiveFrameSoftmax(8).eval()
        pool.cross_attn.frame_softmax = rule
        actual = pool(text, frames)
        torch.testing.assert_allclose(actual, torch.where(rule.sharp[:, :, None], sharp, diffuse))

    def test_reject_partial_gallery_or_training(self):
        rule = AdaptiveFrameSoftmax(12)
        with self.assertRaises(ValueError):
            rule(torch.randn(12,1,12,3))
        with self.assertRaises(ValueError):
            rule.eval()(torch.randn(4,1,12,3))
        with self.assertRaises(ValueError):
            entropy_by_pair(torch.ones(4,2,12,3))
