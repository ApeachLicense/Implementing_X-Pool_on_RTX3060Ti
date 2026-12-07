"""Paired query-level comparison of two exported internal pilot score files.

Inputs are the .npz files written by export_pilot_scores.py for the same 1,000
internal queries (control first, candidate second). Reports R@1/5/10 and their
differences, R@1 gains and losses, a paired percentile bootstrap CI of the R@1
difference over queries and the exact two-sided McNemar p-value. The interval
describes query-to-query variation for these two fixed checkpoints only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def exact_mcnemar(gained, lost):
    """Two-sided exact binomial test on the discordant queries."""
    total = gained + lost
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(gained, lost) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def paired_bootstrap(control, candidate, draws=100000, seed=24, block=5000):
    """Percentile 95% CI (in %p) of mean(candidate - control) by resampling queries."""
    difference = candidate.astype(np.float64) - control.astype(np.float64)
    rng = np.random.default_rng(seed)
    count = len(difference)
    means = np.empty(draws)
    for start in range(0, draws, block):
        size = min(block, draws - start)
        indices = rng.integers(0, count, size=(size, count))
        means[start:start + size] = difference[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return 100 * float(low), 100 * float(high)


def compare(control, candidate, draws=100000, seed=24):
    for key in ('video_ids', 'queries'):
        if not np.array_equal(control[key], candidate[key]):
            raise ValueError(f'The two score files use different {key}')
    result = {'queries': int(len(control['rank']))}
    for k in (1, 5, 10):
        a, b = control['rank'] <= k, candidate['rank'] <= k
        result[f'R{k}'] = {'control': 100 * float(a.mean()), 'candidate': 100 * float(b.mean()),
                           'difference_pp': 100 * float(b.mean() - a.mean()),
                           'gained': int((b & ~a).sum()), 'lost': int((a & ~b).sum())}
    a, b = control['rank'] == 1, candidate['rank'] == 1
    result['R1']['paired_bootstrap_95ci_pp'] = paired_bootstrap(a, b, draws, seed)
    result['R1']['exact_mcnemar_p'] = exact_mcnemar(result['R1']['gained'], result['R1']['lost'])
    result['bootstrap'] = {'draws': draws, 'seed': seed, 'method': 'percentile, numpy default_rng'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--draws', type=int, default=100000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with np.load(args.control) as control, np.load(args.candidate) as candidate:
        result = compare(dict(control), dict(candidate), args.draws)
    result.update(control_file=args.control.name, candidate_file=args.candidate.name)
    text = json.dumps(result, indent=2)
    if args.output:
        if args.output.exists():
            parser.error(f'Output already exists: {args.output}')
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
