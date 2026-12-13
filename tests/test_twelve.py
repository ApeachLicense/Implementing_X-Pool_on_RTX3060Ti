import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from modules.transformer import Transformer
from run_twelve import interleave, ensemble


class InterleavedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.pool = Transformer(SimpleNamespace(embed_dim=8, num_mha_heads=1, transformer_dropout=.3))
        self.texts, self.frames = torch.randn(5, 8), torch.randn(7, 24, 8)

    def test_positions_once_each(self):
        odd, even = interleave(torch.arange(24).view(1,24,1))
        self.assertEqual(odd.flatten().tolist(), list(range(0,24,2)))
        self.assertEqual(even.flatten().tolist(), list(range(1,24,2)))
        with self.assertRaises(ValueError):
            interleave(self.frames[:, :12])

    def test_exact_score_average_and_orientation(self):
        scores, views = ensemble(self.pool.eval(), self.texts, self.frames)
        with torch.no_grad():
            for i in (0, 1):
                pooled = self.pool(self.texts, self.frames[:, i::2])
                manual = cosine_similarity(pooled, self.texts[None, :, :], dim=-1).T
                np.testing.assert_allclose(views[i], manual.numpy(), atol=1e-6)
        np.testing.assert_array_equal(scores, .5*views[0]+.5*views[1])
        swapped = self.frames.view(7,12,2,8).flip(2).reshape(7,24,8)
        np.testing.assert_array_equal(ensemble(self.pool, self.texts, swapped)[0], scores)

    def test_no_training_or_temperature_combination(self):
        with self.assertRaises(ValueError):
            ensemble(self.pool.train(), self.texts, self.frames)
        self.pool.eval().cross_attn.set_eval_temperature(.5)
        with self.assertRaises(ValueError):
            ensemble(self.pool, self.texts, self.frames)
