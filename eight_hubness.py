"""Cross-fit an inverted-softmax probe on saved internal text-to-video scores."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from compare_pilot_scores import compare


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'eight_20261211'
CONTROL_SCORES = ROOT / 'outputs' / 'batch_window_20261203_0100' / 'fifth_clip_s24_scores.npz'


def top1_concentration(scores):
    counts = np.bincount(scores.argmax(axis=1))
    return {'distinct_videos': int(np.count_nonzero(counts)),
            'max_queries_for_one_video': int(counts.max()),
            'queries_on_top_10_videos': int(np.sort(counts)[-10:].sum())}


def probe(control, protocol):
    scores = np.asarray(control['cosine'], dtype=np.float64)
    if scores.shape != (1000, 1000) or not np.isfinite(scores).all():
        raise ValueError('Expected the finite, complete internal 1K pilot score matrix')
    top1 = control['top1_index']
    if not (np.array_equal(top1 == np.arange(len(scores)), control['rank'] == 1)
            and np.array_equal(scores[np.arange(len(scores)), top1], scores.max(axis=1))):
        raise ValueError('Exported top-1 predictions do not match the scores and ranks')
    beta = protocol['temperature_inverse']
    seed = protocol['seed']
    folds = np.array_split(np.random.default_rng(seed).permutation(len(scores)), protocol['folds'])
    adjusted = np.empty_like(scores)
    for index, validation in enumerate(folds):
        reference = np.concatenate([fold for other, fold in enumerate(folds) if other != index])
        adjusted[validation] = scores[validation] - logsumexp(beta * scores[reference], axis=0) / beta
    order = np.argsort(-adjusted, axis=1, kind='stable')
    ranks = 1 + (order == np.arange(len(scores))[:, None]).argmax(axis=1)
    result = compare(control, dict(control, rank=ranks), seed=seed)
    result['model'] = 'fifth_clip_s24'
    result['protocol'] = protocol
    result['reference_source'] = 'opposite internal-validation query fold, transductive diagnostic'
    result['fold_R1'] = [dict(queries=len(fold), control=100 * float((control['rank'][fold] == 1).mean()),
                              candidate=100 * float((ranks[fold] == 1).mean())) for fold in folds]
    result['top1_concentration'] = {'control': top1_concentration(scores),
                                    'candidate': top1_concentration(adjusted)}
    result['advance_to_independent_reference_bank'] = (
        result['R1']['paired_bootstrap_95ci_pp'][0] > 0
        and all(row['candidate'] > row['control'] for row in result['fold_R1']))
    return result


if __name__ == '__main__':
    protocol = json.loads((RESULTS / 'protocol.json').read_text(encoding='utf-8'))['hubness']
    with np.load(CONTROL_SCORES) as data:
        result = probe(dict(data), protocol)
    output = json.dumps(result, indent=2)
    with (RESULTS / 'hubness_probe.json').open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(output + '\n')
    print(output)
