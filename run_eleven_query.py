"""Query-level temperature selection on archived internal score matrices only."""
from datetime import datetime
import json
import sys

import numpy as np
import torch

from compare_pilot_scores import compare
from modules.metrics import t2v_metrics
from modules.soft_target import file_sha256
import run_eleven as fixed
from run_eleven_adaptive import load_controls, PLAN


PROTOCOL = fixed.RESULTS / 'query_protocol.json'


def query_tau(cosine, entropy, seed=24):
    """No labels or diagonal extraction. Fit the cutoff on the other fold."""
    if (cosine.ndim != 2 or cosine.shape != entropy.shape or len(cosine) < 2
            or cosine.shape[1] < 5 or not np.isfinite(cosine).all()
            or not np.isfinite(entropy).all() or entropy.min() < 0 or entropy.max() > 1.00001):
        raise ValueError('Expected finite aligned query by gallery matrices')
    best = np.argsort(-cosine, axis=1, kind='stable')[:, :5]
    means = np.take_along_axis(entropy, best, axis=1).mean(1, dtype=np.float64)
    folds = np.array_split(np.random.default_rng(seed).permutation(len(means)), 2)
    limits = np.empty_like(means)
    fold = np.empty(len(means), dtype=np.int8)
    for i, rows in enumerate(folds):
        calibration = means[folds[1-i]]
        limits[rows] = np.sort(calibration)[(len(calibration)-1)//3]
        fold[rows] = i
    return np.where(means <= limits, .5, 2.), means, limits, fold


def ranked(scores, reference):
    matrix = torch.from_numpy(scores)
    if matrix.shape != reference['cosine'].shape or not torch.isfinite(matrix).all():
        raise ValueError('Invalid score matrix')
    order = matrix.argsort(dim=1, descending=True)
    ranks = order.argsort(dim=1).diag().numpy() + 1
    canonical = t2v_metrics(matrix[:, None, :])
    for k in (1, 5, 10):
        if not np.isclose(canonical[f'R{k}'], 100 * np.mean(ranks <= k)):
            raise ValueError('Evaluator disagrees with retrieved ranks')
    return dict(cosine=scores, rank=ranks, top1_index=order[:, 0].numpy(),
                video_ids=reference['video_ids'], queries=reference['queries'])


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: python run_eleven_query.py')
    p = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    if PLAN['fixed_run'] != p['fixed_run']:
        raise ValueError('Unexpected fixed controls')
    controls = load_controls()
    base = controls[1]
    source = fixed.WORK / 'adaptive' / p['entropy_run'] / 'adaptive.npz'
    if file_sha256(source) != p['entropy_npz_sha256']:
        raise ValueError('Unexpected entropy file')
    with np.load(source, allow_pickle=False) as data:
        for key in ('video_ids', 'queries'):
            np.testing.assert_array_equal(base[key], data[key])
        entropy = data['baseline_pair_entropy']
    if entropy.shape != (1000, 1000):
        raise ValueError('Wrong split size')
    tau, means, limits, fold = query_tau(base['cosine'], entropy)
    scores = np.where(tau[:, None] == .5, controls[.5]['cosine'], controls[2]['cosine'])
    candidate = ranked(scores, base)
    groups = []
    for i in (0, 1):
        idx = fold == i
        groups.append(dict(fold=i, n=int(idx.sum()), cutoff=float(limits[idx][0]),
                           sharp=int((tau[idx] == .5).sum()), control_hits=int((base['rank'][idx] == 1).sum()),
                           candidate_hits=int((candidate['rank'][idx] == 1).sum())))
    for t in (.5, 2):
        for key in ('rank', 'top1_index'):
            np.testing.assert_array_equal(candidate[key][tau == t], controls[t][key][tau == t])
    result = compare(base, candidate)
    tag = datetime.now().strftime('query_%Y%m%d_%H%M%S_%f')
    directory = fixed.WORK / tag
    directory.mkdir()
    path = directory / 'scores.npz'
    np.savez_compressed(path, **candidate, tau=tau, mean_entropy=means, cutoffs=limits, fold=fold)
    report = dict(run=tag, split='internal', optimizer_updates=0, folds=groups, vs_fixed_12=result,
                  changed_top1=int((candidate['top1_index'] != base['top1_index']).sum()),
                  protocol_sha256=file_sha256(PROTOCOL), scores_sha256=file_sha256(path),
                  script_sha256=file_sha256(__file__), checkpoint_sha256=fixed.P['checkpoint_sha256'])
    fixed.write_json(fixed.RESULTS / (tag + '.json'), report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
