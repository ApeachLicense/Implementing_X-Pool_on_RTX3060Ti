"""CPU checks for the caption-agreement soft-target loss (sixth pilot)."""
import contextlib
import copy
import csv
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from compare_pilot_scores import compare, exact_mcnemar
from datasets import fourth_pilot as plan
from modules.grad_cache import accumulation_backward, grad_cache_backward, split_batch
from modules.loss import CLIPLoss, LossFactory, SoftTargetCLIPLoss, paired_loss
from modules.metrics import sim_matrix_training
from modules.soft_target import CaptionBank, batch_relevance, caption_relevance, soft_targets
from tests.test_second_experiment import TinyModel, make_batch


def close(actual, expected, **options):
    # torch.testing.assert_close does not exist in the PyTorch 1.8.1 environment.
    torch.testing.assert_allclose(actual, expected, **options)


def fake_encode(captions, dim=6):
    """Deterministic normalized features from a hash of each caption."""
    rows = []
    for text in captions:
        seed = int(hashlib.sha256(text.encode('utf-8')).hexdigest()[:8], 16)
        rows.append(torch.randn(dim, generator=torch.Generator().manual_seed(seed)))
    features = torch.stack(rows)
    return features / features.norm(dim=1, keepdim=True)


def toy_bank():
    vid2caption = {
        'v0': ['a dog runs', 'a dog runs', 'a puppy plays'],  # repeated caption string
        'v1': ['a man cooks', 'someone cooks pasta'],
        'v2': ['a car drives'],                               # single caption
        'v3': ['people dance', 'a party', 'music plays', 'friends dance'],
    }
    return vid2caption, CaptionBank.build(vid2caption, list(vid2caption), fake_encode)


def soft_batch(bank, rows):
    fields = [bank.fields(video, caption) for video, caption in rows]
    batch = {key: torch.stack([item[key] for item in fields]) for key in fields[0]}
    batch['video_id'] = [video for video, _ in rows]
    return batch


ROWS = [('v0', 'a puppy plays'), ('v1', 'a man cooks'), ('v0', 'a dog runs'),
        ('v3', 'a party'), ('v2', 'a car drives')]


class SoftTargetTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_relevance_is_leave_one_out_caption_agreement(self):
        vid2caption, bank = toy_bank()
        batch = soft_batch(bank, ROWS)
        relevance = batch_relevance(batch, dtype=torch.float64)
        stored = {(v, c): bank.features[bank.caption_row[(v, c)]].double() for v in vid2caption
                  for c in vid2caption[v]}
        for i, (video_i, caption_i) in enumerate(ROWS):
            anchor = stored[(video_i, caption_i)]
            for j, (video_j, _) in enumerate(ROWS):
                others = list(vid2caption[video_j])
                if video_j == video_i and len(others) > 1:
                    others.remove(caption_i)  # remove one copy of the anchor caption
                expected = torch.stack([anchor @ stored[(video_j, c)] for c in others]).mean()
                self.assertAlmostEqual(float(relevance[i, j]), float(expected), places=6, msg=(i, j))
        # The single-caption video keeps its only caption on the diagonal.
        self.assertAlmostEqual(float(relevance[4, 4]), 1.0, places=3)

    def test_targets_are_distributions_with_fixed_diagonal_floor(self):
        relevance = torch.randn(6, 6, dtype=torch.float64) * 0.2
        t2v, v2t = soft_targets(relevance, 0.4, 0.01)
        close(t2v.sum(dim=1), torch.ones(6, dtype=torch.float64))
        close(v2t.sum(dim=0), torch.ones(6, dtype=torch.float64))
        self.assertTrue(bool((t2v.diag() >= 0.6 - 1e-12).all() and (v2t.diag() >= 0.6 - 1e-12).all()))
        self.assertTrue(bool((t2v >= 0).all() and (v2t >= 0).all()))
        for bad in ((1.0, 0.01), (-0.1, 0.01), (0.4, 0.0), (0.4, float('inf'))):
            with self.assertRaises(ValueError):
                soft_targets(relevance, *bad)

    def test_zero_alpha_is_bitwise_clip(self):
        _, bank = toy_bank()
        batch = soft_batch(bank, ROWS)
        scores = torch.randn(5, 5, requires_grad=True)
        scale = torch.tensor(2.0, requires_grad=True)
        expected = CLIPLoss()(scores, scale)
        loss_fn = SoftTargetCLIPLoss(alpha=0.0)
        actual = paired_loss(loss_fn, scores, scale, batch)
        self.assertTrue(torch.equal(actual, expected))
        for a, b in zip(torch.autograd.grad(actual, (scores, scale)),
                        torch.autograd.grad(expected, (scores, scale))):
            self.assertTrue(torch.equal(a, b))
        # alpha = 0 needs no caption bank at all.
        self.assertTrue(torch.equal(paired_loss(loss_fn, scores, scale, {}), expected))

    def test_loss_matches_manual_cross_entropy_and_gradients(self):
        _, bank = toy_bank()
        batch = soft_batch(bank, ROWS)
        scores = (torch.randn(5, 5, dtype=torch.float64) * 0.3).requires_grad_()
        scale = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        alpha, temperature = 0.4, 0.05
        relevance = batch_relevance(batch, dtype=torch.float64)
        logits = scores * scale.exp()
        terms = []
        for i in range(5):  # text-to-video rows
            q = torch.softmax(relevance[i] / temperature, dim=0)
            target = alpha * q + (1 - alpha) * torch.eye(5, dtype=torch.float64)[i]
            terms.append(-(target * torch.log_softmax(logits[i], dim=0)).sum())
        t2v = torch.stack(terms).mean()
        terms = []
        for j in range(5):  # video-to-text columns
            q = torch.softmax(relevance[:, j] / temperature, dim=0)
            target = alpha * q + (1 - alpha) * torch.eye(5, dtype=torch.float64)[j]
            terms.append(-(target * torch.log_softmax(logits[:, j], dim=0)).sum())
        expected = (t2v + torch.stack(terms).mean()) / 2
        actual = paired_loss(SoftTargetCLIPLoss(alpha, temperature), scores, scale, batch)
        close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, (scores, scale)),
                        torch.autograd.grad(expected, (scores, scale))):
            close(a, b)

    def test_identity_teacher_reduces_to_clip(self):
        # A teacher that puts all mass on the paired entries leaves only the one-hot target.
        scores = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        scale = torch.tensor(1.0, dtype=torch.float64)
        relevance = torch.eye(4, dtype=torch.float64)
        actual = SoftTargetCLIPLoss(0.4, 0.001)(scores, scale, relevance)
        close(actual, CLIPLoss()(scores, scale))

    def test_missing_features_or_ids_fail_loudly(self):
        scores, scale = torch.randn(3, 3), torch.tensor(1.0)
        loss_fn = SoftTargetCLIPLoss()
        with self.assertRaisesRegex(ValueError, 'caption_feature'):
            paired_loss(loss_fn, scores, scale, {'video_id': ['a', 'b', 'c']})
        _, bank = toy_bank()
        batch = soft_batch(bank, ROWS[:3])
        del batch['video_id']
        with self.assertRaisesRegex(ValueError, 'video_id'):
            paired_loss(loss_fn, scores, scale, batch)
        with self.assertRaisesRegex(ValueError, 'relevance'):
            loss_fn(scores, scale)

    def test_gradcache_matches_full_batch_with_cross_chunk_duplicates(self):
        _, bank = toy_bank()
        full = TinyModel().train()
        cached = copy.deepcopy(full).train()
        batch = make_batch(5)
        batch.update(soft_batch(bank, ROWS))  # v0 rows 0 and 2 sit in different chunks
        # A warm teacher puts real mass off the diagonal, so CLIP-like behaviour cannot pass.
        loss_fn = SoftTargetCLIPLoss(0.4, 0.5)
        _, q_v2t = soft_targets(batch_relevance(batch), 0.4, 0.5)
        self.assertGreater(float(1 - q_v2t.diag().min()), 0.05)
        torch.manual_seed(2026)
        text, pooled = full(batch)
        expected = paired_loss(loss_fn, sim_matrix_training(text, pooled, 'transformer'),
                               full.clip.logit_scale, batch)
        with torch.no_grad():
            torch.manual_seed(2026)
            reference_text, reference_pooled = copy.deepcopy(full)(batch)
            self.assertNotAlmostEqual(float(expected), float(CLIPLoss()(
                sim_matrix_training(reference_text, reference_pooled, 'transformer'),
                full.clip.logit_scale)), places=4)
        expected.backward()
        torch.manual_seed(2026)
        report = grad_cache_backward(cached, loss_fn, batch, 2, 'transformer', device='cpu')
        self.assertEqual(report['num_chunks'], 3)  # short final chunk
        close(report['loss'], expected.detach())
        for (name, a), b in zip(cached.named_parameters(), full.parameters()):
            close(a.grad, b.grad, atol=1e-6, rtol=1e-5, msg=name)

    def test_accumulation_uses_chunk_level_targets(self):
        _, bank = toy_bank()
        model = TinyModel().train()
        reference = copy.deepcopy(model)
        batch = make_batch(5)
        batch.update(soft_batch(bank, ROWS))
        loss_fn = SoftTargetCLIPLoss(0.4, 0.5)
        torch.manual_seed(42)
        expected = 0
        for chunk in split_batch(batch, 3):
            text, pooled = reference(chunk)
            expected = expected + len(chunk['video_id']) / 5 * paired_loss(
                loss_fn, sim_matrix_training(text, pooled, 'transformer'), reference.clip.logit_scale, chunk)
        expected.backward()
        torch.manual_seed(42)
        actual = accumulation_backward(model, loss_fn, batch, 3, 'transformer', device='cpu')
        close(actual, expected.detach())
        for a, b in zip(model.parameters(), reference.parameters()):
            close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    def test_bank_round_trip_and_split_guard(self):
        vid2caption, bank = toy_bank()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bank.pt'
            bank.save(path)
            loaded = CaptionBank.load(path)
        self.assertTrue(torch.equal(loaded.features, bank.features))
        self.assertTrue(torch.equal(loaded.video_sums, bank.video_sums))
        self.assertEqual(loaded.video_counts.tolist(), [3, 2, 1, 4])
        loaded.check_split(vid2caption, list(vid2caption))
        with self.assertRaisesRegex(ValueError, 'validation captions'):
            loaded.check_split(vid2caption, ['v0', 'v1', 'v2'])
        changed = dict(vid2caption, v1=['a man cooks', 'another caption'])
        with self.assertRaisesRegex(ValueError, 'differ for v1'):
            loaded.check_split(changed, list(vid2caption))
        with self.assertRaises(KeyError):
            loaded.fields('v1', 'not a caption')
        with self.assertRaisesRegex(ValueError, 'L2-normalized'):
            CaptionBank.build({'v': ['x']}, ['v'], lambda texts: torch.ones(len(texts), 3))

    def test_pilot_dataset_attaches_fields_only_for_soft_target(self):
        from datasets.msrvtt_dataset import MSRVTTDataset
        common = dict(msrvtt_train_file=plan.RANDOM, videos_dir='', num_frames=12, video_sample_type='uniform')
        plain = MSRVTTDataset(SimpleNamespace(loss='clip', **common), 'train')
        self.assertIsNone(plain.caption_bank)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bank.pt'
            bank = CaptionBank.build(plain.vid2caption, list(plain.train_vids), fake_encode)
            bank.save(path)
            config = SimpleNamespace(loss='soft_target', soft_target_features=str(path), **common)
            dataset = MSRVTTDataset(config, 'train')
            video, caption = dataset.all_train_pairs[123]
            fields = dataset.caption_bank.fields(video, caption)
            self.assertEqual(fields['caption_feature'].shape, (6,))
            self.assertEqual(int(fields['video_caption_count']), len(dataset.vid2caption[video]))
            with mock.patch('datasets.msrvtt_dataset.VideoCapture.load_frames_from_video',
                            return_value=(torch.zeros(12, 3, 4, 4), None)):
                item = dataset[123]
            self.assertTrue(torch.equal(item['caption_feature'], fields['caption_feature']))
            # A bank built for other videos (e.g. including validation videos) is rejected.
            with (plan.SPLIT_DIR / 'validation.csv').open(encoding='utf-8') as handle:
                validation_video = next(csv.DictReader(handle))['video_id']
            self.assertNotIn(validation_video, plain.train_vids)
            leaked = CaptionBank.build(plain.vid2caption, list(plain.train_vids)[:-1] + [validation_video],
                                       fake_encode)
            leaked.save(path)
            with self.assertRaisesRegex(ValueError, 'differ from the training split'):
                MSRVTTDataset(config, 'train')

    def test_build_features_for_9k_split_with_stub_clip(self):
        """End-to-end bank build with a stub CLIP; the 9K dataset then accepts the bank."""
        import sixth_pilot
        from datasets.msrvtt_dataset import MSRVTTDataset

        class StubTokenizer:
            def __call__(self, texts, **options):
                ids = torch.tensor([[len(text), sum(map(ord, text)) % 997] for text in texts])
                return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}

        class StubCLIP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logit_scale = torch.nn.Parameter(torch.tensor(100.0).log())

            def get_text_features(self, input_ids, attention_mask):
                return torch.stack([input_ids[:, 0].float() + 1, input_ids[:, 1].float() + 1, torch.ones(len(input_ids))], 1)

        with tempfile.TemporaryDirectory() as folder:
            clip_dir = Path(folder) / 'clip'
            clip_dir.mkdir()
            (clip_dir / 'pytorch_model.bin').write_bytes(b'stub weights')
            destination = Path(folder) / 'bank.pt'
            with mock.patch('transformers.CLIPTokenizer.from_pretrained', return_value=StubTokenizer()), \
                    mock.patch('transformers.CLIPModel.from_pretrained', return_value=StubCLIP()), \
                    contextlib.redirect_stdout(io.StringIO()):
                manifest = sixth_pilot.build_features(destination, clip_dir, batch_size=4096, split='9k')
            self.assertEqual((manifest['split'], manifest['videos']), ('9k', 9000))
            self.assertAlmostEqual(manifest['teacher_logit_scale'], 100.0, places=3)
            self.assertTrue(destination.with_suffix('.json').is_file())
            with self.assertRaises(FileExistsError):
                sixth_pilot.build_features(destination, clip_dir, split='9k')
            config = SimpleNamespace(msrvtt_train_file='9k', videos_dir='', num_frames=12,
                                     video_sample_type='uniform', loss='soft_target',
                                     soft_target_features=str(destination))
            dataset = MSRVTTDataset(config, 'train')
            video, caption = dataset.all_train_pairs[-1]
            self.assertEqual(dataset.caption_bank.fields(video, caption)['caption_feature'].shape, (3,))
            # The internal pilot split (8,000 videos) must not accept the 9K bank.
            with self.assertRaisesRegex(ValueError, 'differ from the training split'):
                MSRVTTDataset(SimpleNamespace(**dict(vars(config), msrvtt_train_file=plan.RANDOM)), 'train')

    def test_teacher_audit_statistics(self):
        from sixth_pilot import G0_TEMPERATURES, g0_temperature, teacher_statistics
        _, bank = toy_bank()
        summary, top, sampled = teacher_statistics([ROWS, ROWS[::-1]], bank, threshold=0.0, sample_size=3,
                                                    temperature_grid=(0.01, *G0_TEMPERATURES))
        self.assertEqual(summary['rows'], 10)
        self.assertEqual(summary['rows_with_in_batch_duplicate_video'], 4)
        self.assertEqual(len(top), 3)
        self.assertEqual(len(sampled), 3)
        self.assertGreaterEqual(top[0]['t2v_target'], top[-1]['t2v_target'])
        self.assertTrue(0 <= summary['t2v_off_diagonal_target_mass']['max'] <= 0.4 + 1e-9)
        self.assertEqual(summary['g0_t2v_share_off_diagonal_mass_ge_0.05'][0.01],
                         summary['t2v_rows_off_diagonal_mass_ge']['0.05'])
        shares = {0.01: 0.02, 0.02: 0.09, 0.03: 0.10, 0.05: 0.20}
        self.assertEqual(g0_temperature(shares), 0.01)
        shares[0.01] = 0.019
        self.assertEqual(g0_temperature(shares), 0.03)

    def test_factory_config_and_commands(self):
        from measure_training import training_command
        loss_fn = LossFactory.get_loss(SimpleNamespace(loss='soft_target', soft_target_alpha=0.4,
                                                       soft_target_temperature=0.01))
        self.assertIsInstance(loss_fn, SoftTargetCLIPLoss)
        self.assertEqual((loss_fn.alpha, loss_fn.temperature), (0.4, 0.01))
        command = training_command('x', 32, 0, 1, grad_cache_chunk_size=4, loss='soft_target',
                                   pilot_split=plan.RANDOM, soft_target_features='bank.pt',
                                   soft_target_alpha=0.4, soft_target_temperature=0.01)
        for flag in ('--loss=soft_target', '--soft_target_features=bank.pt',
                     '--soft_target_alpha=0.4', '--soft_target_temperature=0.01', '--num_epochs=1'):
            self.assertIn(flag, command)
        with self.assertRaisesRegex(ValueError, 'caption bank'):
            training_command('x', 32, 0, 1, loss='soft_target')
        with self.assertRaisesRegex(ValueError, 'only used'):
            training_command('x', 32, 0, 1, loss='clip', soft_target_features='bank.pt')
        self.assertNotIn('soft_target', ' '.join(training_command('x', 32, 0, 1, loss='clip')))

    def test_all_config_records_bank_hash_and_rejects_bad_options(self):
        from config.all_config import AllConfig
        from modules.soft_target import file_sha256
        with tempfile.TemporaryDirectory() as folder:
            bank = Path(folder) / 'bank.pt'
            bank.write_bytes(b'bank')
            base = ['train.py', '--exp_name', 'soft', '--output_dir', folder,
                    '--tb_log_dir', str(Path(folder) / 'logs')]
            with mock.patch.object(sys, 'argv', base + ['--loss', 'soft_target',
                                                        '--soft_target_features', str(bank)]):
                config = AllConfig()
            self.assertEqual(config.soft_target_features_sha256, file_sha256(bank))
            self.assertEqual((config.soft_target_alpha, config.soft_target_temperature), (0.4, 0.01))
            with mock.patch.object(sys, 'argv', base):
                self.assertIsNone(AllConfig().soft_target_features_sha256)
            for extra in (['--loss', 'soft_target'],
                          ['--soft_target_features', str(bank)],
                          ['--loss', 'soft_target', '--soft_target_features', str(bank),
                           '--soft_target_alpha', '1'],
                          ['--loss', 'soft_target', '--soft_target_features', str(bank),
                           '--soft_target_temperature', '0']):
                with mock.patch.object(sys, 'argv', base + extra), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        AllConfig()

    def test_resume_rejects_changed_soft_target_settings(self):
        from trainer.base_trainer import BaseTrainer
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.config = SimpleNamespace(loss='soft_target', soft_target_alpha=0.2,
                                         soft_target_temperature=0.01, soft_target_features_sha256='abc')
        saved = {'training_settings': {'loss': 'soft_target', 'soft_target_alpha': 0.4,
                                       'soft_target_temperature': 0.01,
                                       'soft_target_features_sha256': 'abc'}}
        with self.assertRaisesRegex(ValueError, 'soft_target_alpha'):
            trainer._validate_resume_settings(saved, 'checkpoint-last.pth')
        trainer.config.soft_target_alpha = 0.4
        trainer._validate_resume_settings(saved, 'checkpoint-last.pth')
        trainer.config.soft_target_features_sha256 = 'other bank'
        with self.assertRaisesRegex(ValueError, 'soft_target_features_sha256'):
            trainer._validate_resume_settings(saved, 'checkpoint-last.pth')
        # Older CLIP checkpoints without these keys still resume under the defaults.
        trainer.config = SimpleNamespace(loss='clip', soft_target_alpha=0.4, soft_target_temperature=0.01,
                                         soft_target_features_sha256=None)
        trainer._validate_resume_settings({'training_settings': {'loss': 'clip'}}, 'checkpoint-last.pth')

    def test_paired_score_comparison(self):
        queries = np.asarray([f'q{i}' for i in range(10)])
        base = dict(video_ids=queries, queries=queries)
        control = dict(base, rank=np.asarray([1, 2, 1, 7, 1, 3, 1, 12, 1, 1]))
        candidate = dict(base, rank=np.asarray([1, 1, 1, 6, 2, 1, 1, 11, 1, 1]))
        result = compare(control, candidate, draws=2000)
        self.assertEqual((result['R1']['gained'], result['R1']['lost']), (2, 1))
        self.assertAlmostEqual(result['R1']['difference_pp'], 10.0)
        low, high = result['R1']['paired_bootstrap_95ci_pp']
        self.assertLessEqual(low, 10.0)
        self.assertGreaterEqual(high, 10.0)
        self.assertAlmostEqual(exact_mcnemar(2, 1), 1.0)
        self.assertAlmostEqual(exact_mcnemar(0, 6), 2 / 64)
        with self.assertRaisesRegex(ValueError, 'queries'):
            compare(control, dict(candidate, queries=queries[::-1]), draws=10)


if __name__ == '__main__':
    unittest.main()
