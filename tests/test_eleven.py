import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from modules.transformer import MultiHeadedAttention
from run_eleven import paired_entropy, verify_identity


class ElevenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.attn = MultiHeadedAttention(SimpleNamespace(embed_dim=8, num_mha_heads=2)).eval()
        self.text = torch.randn(3, 8)
        self.video = torch.randn(3, 12, 8)

    def reference(self, tau):
        m = self.attn
        q = m.q_proj(self.text).view(3, 2, 4).permute(1, 2, 0)
        k = m.k_proj(self.video).view(3, 12, 2, 4).permute(0, 2, 1, 3)
        v = m.v_proj(self.video).view(3, 12, 2, 4).permute(0, 2, 3, 1)
        z = (k @ q) / math.sqrt(4)
        weights = torch.softmax(z if tau == 1 else z / tau, dim=2)
        return m.out_proj((v @ weights).permute(0, 3, 1, 2).reshape(3, 3, 8))

    def test_default_bitwise_identity_and_temperature(self):
        m = self.attn
        expected = self.reference(1)
        self.assertTrue(torch.equal(m(self.text, self.video), expected))
        self.assertEqual(len(m.state_dict()), 8)
        for tau in (1, .5, 2):
            m.set_eval_temperature(tau)
            self.assertTrue(torch.equal(m(self.text, self.video), self.reference(tau)))
        self.assertTrue(torch.equal(m.train()(self.text, self.video), expected))

    def test_entropy_of_paired_frames(self):
        z = torch.randn(3, 1, 12, 3)
        h = [paired_entropy((z/tau).softmax(2)) for tau in (.5, 1., 2.)]
        self.assertTrue(np.all(h[0] < h[1]) and np.all(h[1] < h[2]))
        z[0, :, :, 0] = 0
        self.assertAlmostEqual(float(paired_entropy(z.softmax(2))[0]), 1., places=6)

    def test_invalid_temperature(self):
        for value in (0, -1., math.nan, math.inf):
            with self.assertRaises(ValueError):
                self.attn.set_eval_temperature(value)

    def test_reference_gate(self):
        data = dict(video_ids=['a','b'], queries=['x','y'], rank=[1,1], top1_index=[0,1],
                    cosine=np.eye(2))
        self.assertEqual(verify_identity(data, data), 0)
        for key, wrong in [('rank',[1,2]), ('top1_index',[1,0]), ('queries',['y','x']),
                           ('cosine',np.zeros((2,2)))]:
            with self.assertRaises(ValueError):
                verify_identity(data, dict(data, **{key: wrong}))
