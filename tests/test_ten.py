"""Agreement loss tests use no evaluation data or review labels."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from modules.grad_cache import grad_cache_backward
from modules.loss import CLIPLoss, LossFactory, paired_loss
from modules.metrics import sim_matrix_training
from tests.test_second_experiment import TinyModel, make_batch, make_trainer
from run_ten import passes_gate, main, pilot


class AgreementTests(unittest.TestCase):
    def test_exact_gate(self):
        for gained, lost, lower, accepted in [(11, 1, .1, True), (10, 1, .2, False),
                                               (10, 0, 0., False), (20, 2, -.1, False)]:
            result = dict(queries=1000, R1=dict(gained=gained, lost=lost,
                                                paired_bootstrap_95ci_pp=[lower, 2.]))
            self.assertEqual(passes_gate(result), accepted)

    def test_pilot_only_exports_internal_and_uses_clip_as_gate(self):
        import run_ten
        with patch.object(run_ten, 'preflight', return_value=('clip', 'eight')), \
                patch.object(run_ten, 'train'), patch.object(run_ten, 'matched'), \
                patch.object(run_ten, 'export', return_value=('candidate', {})) as export, \
                patch.object(run_ten, 'paired') as paired, patch.object(run_ten, 'save_result'), \
                patch.object(run_ten, 'stage'):
            paired.side_effect = [dict(queries=1000, R1=dict(gained=5, lost=6,
                                  paired_bootstrap_95ci_pp=[-.5, .2])), {'secondary': True}]
            self.assertFalse(pilot())
            export.assert_called_once_with(run_ten.PILOT, 'internal')
            self.assertEqual(paired.call_args_list[0].args, ('clip', 'candidate'))

    def test_both_gate_outcomes_stop_after_pilot(self):
        import run_ten
        with tempfile.TemporaryDirectory() as tmp, patch.object(run_ten, 'WORK', Path(tmp)), \
                patch.object(run_ten, 'execute'), patch.object(run_ten, 'stage'), \
                patch.object(run_ten, 'pilot') as gate, patch.object(run_ten, 'full') as full, \
                patch.object(run_ten.os, 'chdir'), patch.dict(run_ten.os.environ), \
                patch.object(run_ten, 'ctypes'):
            gate.return_value = False
            main()
            full.assert_not_called()
            gate.return_value = True
            main()
            self.assertEqual(gate.call_count, 2)
            full.assert_not_called()

    def setUp(self):
        torch.manual_seed(24)
        self.loss = LossFactory.get_loss(SimpleNamespace(loss='agreement'))

    def test_intersection_and_gradient(self):
        data = {'video_id': ['a', 'a', 'b', 'c']}
        # Row 0 agrees after masking duplicate IDs, row 1 disagrees,
        # row 2 fails the teacher threshold, row 3 has ties.
        rel = torch.tensor([[.5,.9,.6,.4],[.9,.3,.6,.5],[.5,.2,.8,.1],
                            [.7,.7,.2,.7]], requires_grad=True)
        sims = torch.tensor([[.8,.9,.6,.5],[.1,.2,.3,.4],[.6,.1,.8,.5],
                             [.5,.5,.3,.6]], requires_grad=True)
        scale = torch.tensor(2., requires_grad=True)
        expected = torch.ones_like(sims)
        expected[0, 2] = expected[3, 0] = .75
        with patch('modules.loss.batch_relevance', return_value=rel):
            self.assertTrue(torch.equal(self.loss.weights(sims, data), expected))
            actual = paired_loss(self.loss, sims, scale, data)
        logits = sims * scale.exp() + expected.log()
        gold = torch.arange(4)
        ref = (F.cross_entropy(logits, gold) + F.cross_entropy(logits.T, gold)) / 2
        torch.testing.assert_allclose(actual, ref)
        gs, gl, gt = torch.autograd.grad(actual, (sims, scale, rel), allow_unused=True)
        self.assertIsNone(gt)
        for got, want in zip((gs, gl), torch.autograd.grad(ref, (sims, scale))):
            torch.testing.assert_allclose(got, want)

    def test_no_cross_video(self):
        for n in (1, 3):
            sims = torch.rand(n, n, requires_grad=True)
            scale = torch.tensor(4.)
            with patch('modules.loss.batch_relevance', return_value=sims.detach()):
                actual = self.loss(sims, scale, {'video_id': ['a'] * n})
            torch.testing.assert_allclose(actual, CLIPLoss()(sims, scale))

    def test_replay_short_chunk_duplicate_cross_boundary(self):
        model = TinyModel().train()
        replay = copy.deepcopy(model)
        batch = make_batch(5)
        batch['video_id'] = ['a', 'b', 'c', 'a', 'd']
        torch.manual_seed(2026)
        text, video = model(batch)
        sims = sim_matrix_training(text, video, 'transformer')
        rel = sims.detach().clone()
        rel.fill_diagonal_(-2.)
        with patch('modules.loss.batch_relevance', return_value=rel):
            self.assertEqual(int((self.loss.weights(sims, batch) < 1).sum()), 5)
            loss = paired_loss(self.loss, sims, model.clip.logit_scale, batch)
            loss.backward()
            torch.manual_seed(2026)
            result = grad_cache_backward(replay, self.loss, batch, 3, 'transformer', device='cpu')
        torch.testing.assert_allclose(result['loss'], loss.detach())
        for a, b in zip(model.parameters(), replay.parameters()):
            torch.testing.assert_allclose(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    def test_resume_rejects_changed_method_or_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = make_trainer(tmp, 3)
            trainer.config.loss = 'agreement'
            trainer.config.soft_target_features_sha256 = 'frozen'
            for method, bank in [('agreement', 'frozen'), ('negative_weighting', 'frozen'), ('agreement', 'different')]:
                ckpt = {'training_settings': {'loss': method, 'soft_target_features_sha256': bank,
                                               'grad_cache_chunk_size': 3}}
                if method == 'agreement' and bank == 'frozen':
                    trainer._validate_resume_settings(ckpt, '')
                else:
                    with self.assertRaises(ValueError):
                        trainer._validate_resume_settings(ckpt, '')
