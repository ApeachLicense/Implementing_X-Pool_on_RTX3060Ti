import unittest

from batch_pilot import ARMS, BATCH_SIZES
from datasets import fourth_pilot as plan
from datasets.resumable import ResumableBatchSampler
from fourth_pilot import audit


class FourthPilotTests(unittest.TestCase):
    def test_published_split_and_exposure_through_actual_loaders(self):
        results = audit()
        for arm, counts in {'A': (47, 98), 'B': (1000, 2112), 'C': (1000, 2112)}.items():
            row = results[arm]
            self.assertEqual((row['duplicate_batches'], row['extra_positive_rows']), counts)
        self.assertNotEqual(results['A']['order_sha256'], results['C']['order_sha256'])

    def test_larger_batches_match_the_published_clip_pilot_order(self):
        results = audit({'b32': (plan.RANDOM, 'clip'), **ARMS}, BATCH_SIZES)
        self.assertEqual([results[name]['steps'] for name in ('b32', 'b48', 'b64')], [1000, 667, 500])
        self.assertTrue(all(row['pairs'] == 32000 for row in results.values()))
        self.assertEqual(results['b32']['order_sha256'],
                         '1393b484c5512397a025928c16b91ef7b1d1fffb94f4f9a93b3d82b016522c3b')

    def test_distinct_caption_requirement(self):
        rows = [('video', 'repeated caption')] * 32
        with self.assertRaisesRegex(ValueError, 'distinct two-caption'):
            plan.pilot_order(rows, plan.PAIRED, steps=1)

    def test_paired_order_survives_checkpoint_resume(self):
        rows = [(str(i // 4), str(i % 4)) for i in range(96)]
        sampler = ResumableBatchSampler(96, 32, 24)
        sampler.order[:] = sampler.order.new_tensor(plan.pilot_order(rows, plan.PAIRED, steps=3))
        batches = list(sampler)
        sampler.mark_completed(0)
        resumed = ResumableBatchSampler(96, 32, 24)
        resumed.load_state_dict(sampler.state_dict())
        resumed.set_epoch(1)
        self.assertEqual(list(resumed), batches[1:])
