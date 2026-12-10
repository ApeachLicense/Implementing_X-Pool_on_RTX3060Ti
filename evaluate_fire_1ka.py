"""Compare fixed official 1K-A rankings using the public FIRE relevance judgments."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from compare_pilot_scores import exact_mcnemar, paired_bootstrap


OFFICIAL = Path('data/MSRVTT/MSRVTT_JSFUSION_test.csv')
ARMS = ('clip', 'soft_target')
FIRE_LABELS = ('relevant', 'irrelevant', 'disagreement', 'unjudged')
STATUSES = ('official_positive', 'additional_positive', 'judged_negative', 'disagreement', 'unjudged')
RESOLVED = frozenset(STATUSES[:3])
POSITIVE = frozenset(STATUSES[:2])


def read_split(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return [(row['sentence'], row['video_id']) for row in csv.DictReader(handle)]


def load_fire(path, split):
    release = json.loads(path.read_text(encoding='utf-8'))
    queries, gallery = map(set, zip(*split))
    mapping = {}
    for section in ('annotations', 'disagreements'):
        for row in release[section]:
            key = row['query'], row['video_id']
            status = row['label'] if section == 'annotations' else 'disagreement'
            if row['dataset'] != 'MSRVTT' or key[0] not in queries or key[1] not in gallery:
                raise ValueError('FIRE contains an annotation outside the official 1K-A queries or gallery')
            if key in mapping or status not in FIRE_LABELS[:3]:
                raise ValueError('FIRE contains duplicate annotation keys or an unknown label')
            mapping[key] = status
    return mapping


def load_predictions(path, split, fire):
    queries, gallery = map(np.asarray, zip(*split))
    count = len(split)
    with np.load(path, allow_pickle=False) as export:
        if not np.array_equal(export['queries'], queries) or not np.array_equal(export['video_ids'], gallery):
            raise ValueError(f'Query text or video order in {path} does not match the official 1K-A CSV')
        indices, ranks = export['top1_index'], export['rank']
        if (indices.shape != (count,) or ranks.shape != (count,) or indices.dtype.kind not in 'ui'
                or ranks.dtype.kind not in 'ui' or np.any((indices < 0) | (indices >= count))
                or np.any((ranks < 1) | (ranks > count))):
            raise ValueError(f'Invalid top-1 indices or ranks in {path}')
        recall = [100 * int((ranks <= k).sum()) / count for k in (1, 5, 10)]
        if not np.array_equal(ranks == 1, gallery[indices] == gallery) or not np.allclose(recall, export['recall']):
            raise ValueError(f'Exported top-1 or recall disagrees with the recorded ranks in {path}')
    rows = []
    for (query, gold), candidate in zip(split, gallery[indices].tolist()):
        human_label = fire.get((query, candidate), 'unjudged')
        status = ('official_positive' if candidate == gold else
                  {'relevant': 'additional_positive', 'irrelevant': 'judged_negative'}.get(human_label, human_label))
        rows.append({'top1_video_id': candidate, 'fire_label': human_label, 'status': status})
    return rows, recall


def summarize_arm(rows, recall):
    labels = Counter(row['fire_label'] for row in rows)
    statuses = Counter(row['status'] for row in rows)
    resolved = sum(statuses[key] for key in RESOLVED)
    return {
        'official_r1_r5_r10_pct': recall,
        'fire_label_counts': {name: labels[name] for name in FIRE_LABELS},
        'top1_status_counts': {name: statuses[name] for name in STATUSES},
        'fire_labeled_top1': labels['relevant'] + labels['irrelevant'],
        'resolved_top1_including_official_gold': resolved,
        'resolved_top1_pct': 100 * resolved / len(rows),
        'resolved_official_misses': statuses['additional_positive'] + statuses['judged_negative'],
    }


def summarize_pairs(control, candidate):
    paired = [(a['status'], b['status']) for a, b in zip(control, candidate)
              if a['status'] in RESOLVED and b['status'] in RESOLVED]
    result = {
        'jointly_resolved_queries': len(paired),
        'jointly_resolved_pct': 100 * len(paired) / len(control),
        'both_top1_binary_fire_labeled': sum(a['fire_label'] in FIRE_LABELS[:2] and b['fire_label'] in FIRE_LABELS[:2]
                                           for a, b in zip(control, candidate)),
    }
    if paired:
        a, b = (np.asarray(side) for side in zip(*paired))
        a_hit, b_hit = np.isin(a, tuple(POSITIVE)), np.isin(b, tuple(POSITIVE))
        gained, lost = int((b_hit & ~a_hit).sum()), int((a_hit & ~b_hit).sum())
        result.update({
            'model_order': list(ARMS),
            'single_r1_on_same_subset_pct': [100 * float((side == 'official_positive').mean()) for side in (a, b)],
            'multi_c1_pct': [100 * float(hits.mean()) for hits in (a_hit, b_hit)],
            'multi_c1_delta_pp': 100 * (gained - lost) / len(paired),
            'multi_c1_paired_bootstrap_95ci_pp': paired_bootstrap(a_hit, b_hit),
            'soft_target_only_hits': gained, 'clip_only_hits': lost,
            'exact_mcnemar_p': exact_mcnemar(gained, lost),
            'bootstrap_draws': 100000, 'bootstrap_seed': 24,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-split', type=Path, default=OFFICIAL)
    parser.add_argument('--fire-reference-split', type=Path, required=True)
    parser.add_argument('--fire-labels', type=Path, required=True)
    parser.add_argument('--clip-scores', type=Path, required=True)
    parser.add_argument('--soft-target-scores', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    split = read_split(args.official_split)
    reference = read_split(args.fire_reference_split)
    if len(split) != 1000 or len({gold for _, gold in split}) != 1000 or split != reference:
        raise ValueError('Expected exact ordered match of all 1,000 query/gold rows with FIRE’s reference split')
    fire = load_fire(args.fire_labels, split)
    clip, clip_recall = load_predictions(args.clip_scores, split, fire)
    soft, soft_recall = load_predictions(args.soft_target_scores, split, fire)
    inputs = {
        role: {'file': path.name, 'sha256': sha256(path.read_bytes()).hexdigest()}
        for role, path in vars(args).items() if role != 'output_dir'
    }
    counts = Counter(fire.values())
    report = {
        'evaluation_split': 'MSR-VTT JSFusion 1K-A', 'query_rows': len(split),
        'exact_ordered_reference_split_match': True,
        'distinct_query_texts': len({query for query, _ in split}),
        'fire_gallery_videos_with_judgment': len({video for _, video in fire}),
        'fire_label_counts': {name: counts[name] for name in FIRE_LABELS[:3]},
        'inputs': inputs,
        'clip': summarize_arm(clip, clip_recall),
        'soft_target': summarize_arm(soft, soft_recall),
        'paired': summarize_pairs(clip, soft),
        'interpretation': 'Paired C@1 conditions on queries where both top-1 predictions are resolved by the official gold or a binary FIRE label. The official R@K uses all 1,000 queries. Unjudged FIRE pairs and unresolved disagreements are excluded from paired C@1.',
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    fields = ['query_index', 'sentence', 'gold_video_id'] + [f'{arm}_{key}' for arm in ARMS for key in clip[0]]
    with (args.output_dir / 'queries.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(fields)
        for index, ((query, gold), a, b) in enumerate(zip(split, clip, soft)):
            writer.writerow([index, query, gold, *a.values(), *b.values()])
    report_path = args.output_dir / 'fire_comparison.json'
    with report_path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(report_path)


if __name__ == '__main__':
    main()
