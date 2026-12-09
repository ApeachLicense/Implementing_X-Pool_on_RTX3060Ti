"""CPU checks for the blinded discordant-query judgement sheet."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import discordant_judgements as dj


def scores(rank, top1):
    ids = np.asarray([f'video{i}' for i in range(len(rank))])
    return dict(video_ids=ids, queries=np.asarray([f'caption {i}' for i in range(len(rank))]),
                rank=np.asarray(rank), top1_index=np.asarray(top1))


# Query 0: both right. 1: control right, candidate wrong (lost). 2: candidate right (gained).
# 3: both wrong. 4: lost. 5: gained.
CONTROL = scores([1, 1, 3, 2, 1, 4], [0, 1, 5, 0, 4, 2])
CANDIDATE = scores([1, 2, 1, 5, 6, 1], [0, 3, 2, 1, 0, 5])


class DiscordantJudgementTests(unittest.TestCase):
    def test_items_are_the_missing_models_top1_for_discordant_queries(self):
        items = dj.discordant_items(CONTROL, CANDIDATE)
        found = {(row['query_index'], row['video'], row['returned_by'], row['outcome']) for row in items}
        self.assertEqual(found, {(1, 'video3', 'candidate', 'candidate_lost'),
                                 (4, 'video0', 'candidate', 'candidate_lost'),
                                 (2, 'video5', 'control', 'candidate_gained'),
                                 (5, 'video2', 'control', 'candidate_gained')})
        self.assertEqual([row['item'] for row in items], ['001', '002', '003', '004'])
        self.assertEqual(items, dj.discordant_items(CONTROL, CANDIDATE))  # fixed shuffle
        with self.assertRaisesRegex(ValueError, 'queries'):
            dj.discordant_items(CONTROL, dict(CANDIDATE, queries=CANDIDATE['queries'][::-1]))
        broken = dict(CANDIDATE, top1_index=np.asarray([0, 1, 2, 1, 0, 5]))
        with self.assertRaisesRegex(ValueError, 'own video'):
            dj.discordant_items(CONTROL, broken)

    def test_build_writes_a_blinded_sheet_and_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.savez(folder / 'control.npz', **CONTROL)
            np.savez(folder / 'candidate.npz', **CANDIDATE)
            out = folder / 'sheet'
            calls = []

            def fake_frames(videos_dir, video):
                calls.append(video)
                return torch.rand(12, 3, 224, 224), list(range(12))

            key = dj.build(folder / 'control.npz', folder / 'candidate.npz', out, videos_dir=folder,
                           load_frames=fake_frames)
            with (out / 'sheet.csv').open(encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row['item'] for row in rows], ['001', '002', '003', '004'])
            text = (out / 'sheet.csv').read_text(encoding='utf-8-sig')
            for hidden in ('video', 'control', 'candidate', 'rank'):
                self.assertNotIn(hidden, text)
            self.assertEqual(len(list((out / 'frames').glob('item_*.png'))), 4)
            self.assertEqual(sorted(calls), sorted(item['video'] for item in key['items']))
            self.assertEqual(json.loads((out / 'key.json').read_text(encoding='utf-8'))['queries_total'], 6)
            with self.assertRaises(FileExistsError):
                dj.build(folder / 'control.npz', folder / 'candidate.npz', out)

    def test_score_strict_lenient_and_unsure_bounds(self):
        key = {'queries_total': 6, 'items': dj.discordant_items(CONTROL, CANDIDATE)}
        by_query = {row['query_index']: row['item'] for row in key['items']}
        # Lost query 1: candidate's top-1 relevant. Lost query 4: unsure.
        # Gained query 2: control's top-1 irrelevant. Gained query 5: control's top-1 relevant.
        labels = {by_query[1]: '관련', by_query[4]: '판정 불가', by_query[2]: '비관련', by_query[5]: 'relevant'}
        result = dj.score(key, labels)
        self.assertEqual(result['discordant_queries'], 4)
        self.assertAlmostEqual(result['strict_r1']['difference_pp'], 0.0)
        lenient = result['lenient_hit1']['unsure_as_irrelevant']
        self.assertEqual((lenient['candidate_gained'], lenient['candidate_lost']), (1, 1))
        low, high = result['lenient_hit1']['difference_pp_bounds']
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 100 / 6)
        with self.assertRaisesRegex(ValueError, 'no valid judgement'):
            dj.score(key, dict(labels, **{by_query[1]: ''}))
        with self.assertRaisesRegex(ValueError, 'no valid judgement'):
            dj.score(key, dict(labels, **{by_query[1]: 'maybe'}))

    def test_mcnemar_matches_reference_values(self):
        self.assertAlmostEqual(dj.exact_mcnemar(34, 48), 0.15067520762630382)
        self.assertEqual(dj.exact_mcnemar(0, 0), 1.0)


if __name__ == '__main__':
    unittest.main()
