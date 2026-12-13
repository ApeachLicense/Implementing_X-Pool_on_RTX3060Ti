import unittest
import numpy as np

from run_eleven_query import query_tau, ranked


class QueryTemperatureTests(unittest.TestCase):
    def test_uses_only_top_five_and_other_fold(self):
        x = np.tile(np.arange(7), (12, 1))
        h = np.repeat((np.arange(12) / 12.)[:, None], 7, axis=1)
        h[:, :2] = 1
        tau, mean, cutoff, fold = query_tau(x, h)
        np.testing.assert_allclose(mean, np.arange(12)/12.)
        for i in range(12):
            other = np.sort(mean[fold != fold[i]])
            self.assertEqual(cutoff[i], other[1])
            self.assertEqual(tau[i], .5 if mean[i] <= other[1] else 2.)
        h[fold == 0] = .9
        np.testing.assert_array_equal(query_tau(x, h)[2][fold == 0], cutoff[fold == 0])

    def test_gallery_permutation_and_invalid_input(self):
        rng = np.random.default_rng(2)
        x, h = rng.random((2, 17, 23))
        a = query_tau(x, h)
        b = query_tau(x[:, ::-1], h[:, ::-1])
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)
        with self.assertRaises(ValueError):
            query_tau(x, h[:, :-1])

    def test_canonical_ranks(self):
        x = np.eye(6, dtype=np.float32)
        x[0, 1] = 2
        result = ranked(x, dict(video_ids=np.arange(6), queries=np.arange(6), cosine=x))
        np.testing.assert_array_equal(result['rank'], [2, 1, 1, 1, 1, 1])
