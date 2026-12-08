"""Prepare a blind frame review and score the fixed internal soft-target comparison."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
import re

import numpy as np


WINDOW = Path('outputs/sixth_window_20261208_2100')
CONTROL = Path('outputs/batch_window_20261203_0100/fifth_clip_s24_scores.npz')
CANDIDATE = WINDOW / 'sixth_soft_s24_scores.npz'
REVIEW = Path('.cache/seventh_one_to_many')
ARMS = ('clip', 'soft_target')
LABELS = ('relevant', 'irrelevant', 'uncertain')
SEED = 24
MAX_PER_TERTILE = 30
BOOTSTRAP_DRAWS = 10000


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def load_queries(control, candidate, calibration_dir):
    rows = []
    with np.load(control, allow_pickle=False) as clip, np.load(candidate, allow_pickle=False) as soft:
        ids, captions = clip['video_ids'], clip['queries']
        if len(ids) != 1000 or len(set(ids)) != 1000 or not all(
                np.array_equal(clip[key], soft[key]) for key in ('video_ids', 'queries')):
            raise ValueError('The exports must use the same fixed 1,000 internal queries and gallery')
        calibrations = [read_csv(calibration_dir / f'{path.stem}_calibration.csv') for path in (control, candidate)]
        if any(len(records) != len(ids) for records in calibrations):
            raise ValueError('The 1,000 calibration rows must align with the score exports')
        for i, (video, caption) in enumerate(zip(ids.tolist(), captions.tolist())):
            row = {'index': i, 'ground_truth': video, 'caption': caption, 'predictions': {}}
            for name, scores, records in zip(ARMS, (clip, soft), calibrations):
                top1 = str(ids[scores['top1_index'][i]])
                record = records[i]
                if (int(record['query_index']), record['video_id'], record['top1_video_id'], int(record['hit'])) != (
                        i, video, top1, int(scores['rank'][i] == 1)) or (scores['rank'][i] == 1) != (top1 == video):
                    raise ValueError(f'Export and calibration disagree on {name} query {i}')
                ambiguity = int(record['other_videos'])
                if row.get('ambiguity', ambiguity) != ambiguity:
                    raise ValueError(f'Ambiguity differs across the models on query {i}')
                probability = float(record['out_of_fold_confidence'])
                if not 0 <= probability <= 1 or ambiguity < 0:
                    raise ValueError(f'Invalid ambiguity or confidence on query {i}')
                row['ambiguity'] = ambiguity
                row['predictions'][name] = {'video_id': top1, 'confidence': probability}
            rows.append(row)
    return rows


def select_review(rows):
    order = sorted(range(len(rows)), key=lambda i: (rows[i]['ambiguity'], rows[i]['index']))
    rng = np.random.default_rng(SEED)
    samples, pairs, coverage = [], [], []
    for tertile, indices in enumerate(np.array_split(order, 3), start=1):
        eligible = [int(i) for i in indices if any(
            pred['video_id'] != rows[i]['ground_truth'] for pred in rows[i]['predictions'].values())]
        selected = rng.choice(eligible, min(MAX_PER_TERTILE, len(eligible)), replace=False).tolist()
        coverage.append({'tertile': tertile, 'gallery_queries': len(indices), 'eligible_failures': len(eligible),
                         'sampled_queries': len(selected)})
        for i in selected:
            row = dict(rows[i], tertile=tertile)
            samples.append(row)
            wrong = {pred['video_id'] for pred in row['predictions'].values()} - {row['ground_truth']}
            pairs.extend({'index': row['index'], 'video_id': video, 'caption': row['caption']} for video in sorted(wrong))
    rng.shuffle(pairs)
    for j, pair in enumerate(pairs, start=1):
        pair['id'] = f'item-{j:03d}'
    return {'seed': SEED, 'queries': samples, 'pairs': pairs, 'coverage': coverage}


def render_frames(source, destination):
    from PIL import Image
    from datasets.video_capture import VideoCapture

    frames, _ = VideoCapture.load_frames_from_video(str(source.resolve()), 12, 'uniform')
    image = Image.new('RGB', (3 * 224, 2 * 144), '#f4f4f4')
    for col, position in enumerate((0, 2, 4, 6, 8, 11)):
        thumb = Image.fromarray((frames[position].permute(1, 2, 0).numpy() * 255).round().astype('uint8'))
        thumb.thumbnail((220, 140), Image.LANCZOS)
        x = (col % 3) * 224 + (224 - thumb.width) // 2
        y = (col // 3) * 144 + (144 - thumb.height) // 2
        image.paste(thumb, (x, y))
    image.save(destination, quality=88)


def prepare(args):
    from shutil import copyfile
    from run_training_session import default_asset

    plan = select_review(load_queries(args.control, args.candidate, args.calibration_dir))
    sources = args.videos_dir or default_asset('data/MSRVTT/vids')
    for pair in plan['pairs']:
        video = pair['video_id']
        if not re.fullmatch(r'video\d+', video) or not (sources / f'{video}.mp4').is_file():
            raise FileNotFoundError(f'Missing or invalid input video: {video}')
    out = args.review_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / 'frames').mkdir()
    cached = {}
    articles = []
    for pair in plan['pairs']:
        video, item = pair['video_id'], pair['id']
        frame_path = out / 'frames' / f'{item}.jpg'
        if video in cached:
            copyfile(cached[video], frame_path)
        else:
            render_frames(sources / f'{video}.mp4', frame_path)
            cached[video] = frame_path
        articles.append(f'<article><h2>{item}</h2><p>{escape(pair["caption"])}</p>'
                        f'<img src="frames/{item}.jpg" alt="후보 영상의 균등 샘플 프레임 6장" loading="lazy"></article>')
    page = ('<!doctype html><html lang="ko"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>영상 관련성 판정</title><style>body{font:16px system-ui;max-width:740px;margin:auto;padding:20px}'
            'article{border-top:1px solid #bbb;margin-top:24px;padding-top:12px}img{display:block;width:100%}</style>'
            '<h1>영상 관련성 판정</h1><p>질의가 영상의 주요 내용에 맞는지 확인하고 labels.csv에 항목별로 기록해 주세요. '
            '관련은 relevant, 비관련은 irrelevant, 프레임만으로 판단하기 어려우면 uncertain입니다.</p>')
    (out / 'index.html').write_text(page + '\n'.join(articles) + '</html>\n', encoding='utf-8')
    with (out / 'labels.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('item_id', 'judgement'))
        writer.writerows((pair['id'], '') for pair in plan['pairs'])
    (out / 'scoring_key.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{len(plan["queries"])} queries, {len(plan["pairs"])} review items: {out / "index.html"}')


def outcomes(plan, labels):
    ids = {(pair['index'], pair['video_id']): pair['id'] for pair in plan['pairs']}
    samples = []
    for row in plan['queries']:
        single, multi, confidence = [], [], []
        missing = False
        for name in ARMS:
            pred = row['predictions'][name]
            video = pred['video_id']
            hit = video == row['ground_truth']
            label = 'relevant' if hit else labels[ids[row['index'], video]]
            missing |= label in ('', 'uncertain')
            single.append(hit)
            multi.append(label == 'relevant')
            confidence.append(pred['confidence'])
        if not missing:
            samples.append({'tertile': row['tertile'], 'ambiguity': row['ambiguity'], 'single': single,
                            'multi': multi, 'confidence': confidence})
    return samples


def gap_slope(x, gap):
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = np.square(centered).sum(axis=-1)[..., None]
    covariance = (centered[..., None] * (gap - gap.mean(axis=-2, keepdims=True))).sum(axis=-2)
    return np.divide(covariance, variance, out=np.full_like(covariance, np.nan), where=variance > 0)


def summarize(rows, draws=BOOTSTRAP_DRAWS, regression=False):
    if not rows:
        return {'scorable_queries': 0}
    single, multi, confidence = (np.array([row[key] for row in rows], dtype=float)
                                 for key in ('single', 'multi', 'confidence'))
    single_delta, multi_delta = single[:, 1] - single[:, 0], multi[:, 1] - multi[:, 0]
    changes = 100 * np.column_stack((multi_delta, multi_delta - single_delta))
    strata = np.array([row['tertile'] for row in rows])
    rng = np.random.default_rng(SEED)
    sampled_indices = []
    for level in np.unique(strata):
        indices = np.flatnonzero(strata == level)
        sampled_indices.append(rng.choice(indices, size=(draws, len(indices)), replace=True))
    picks = np.concatenate(sampled_indices, axis=1)
    samples = changes[picks].mean(axis=1)
    intervals = np.quantile(samples, (0.025, 0.975), axis=0).T.tolist()
    result = {'scorable_queries': len(rows), 'model_order': list(ARMS),
              'single_hit_at_1_pct': (100 * single.mean(axis=0)).tolist(),
              'multi_hit_at_1_pct': (100 * multi.mean(axis=0)).tolist(),
              'multi_hit_at_1_delta_pp': float(changes[:, 0].mean()),
              'multi_hit_at_1_delta_ci_pp': intervals[0],
              'delta_change_from_single_pp': float(changes[:, 1].mean()),
              'delta_change_from_single_ci_pp': intervals[1],
              'single_correct_minus_confidence_pp': (100 * (single - confidence).mean(axis=0)).tolist(),
              'multi_correct_minus_confidence_pp': (100 * (multi - confidence).mean(axis=0)).tolist()}
    ambiguity = np.array([row['ambiguity'] for row in rows], dtype=float)
    if regression and ambiguity.min() < ambiguity.max():
        slope_draws = gap_slope(ambiguity[picks], (multi - single)[picks])
        result['gap_slope_per_additional_video'] = {
            'single': gap_slope(ambiguity, single - confidence).tolist(),
            'multi': gap_slope(ambiguity, multi - confidence).tolist(),
            'multi_minus_single': gap_slope(ambiguity, multi - single).tolist(),
            'multi_minus_single_ci': np.nanquantile(slope_draws, (0.025, 0.975), axis=0).T.tolist(),
        }
    return result


def score(args):
    out = args.review_dir
    plan = json.loads((out / 'scoring_key.json').read_text(encoding='utf-8'))
    labels = {}
    for row in read_csv(out / 'labels.csv'):
        item, judgement = row['item_id'], row['judgement'].strip().casefold()
        if item in labels or judgement not in ('', *LABELS):
            raise ValueError(f'Duplicate ID or unsupported judgement: {item} / {judgement}')
        labels[item] = judgement
    if set(labels) != {pair['id'] for pair in plan['pairs']}:
        raise ValueError('labels.csv must preserve every generated item ID')
    samples = outcomes(plan, labels)
    summary = {'review_items': len(labels), 'judgements': {label: list(labels.values()).count(label)
               for label in ('', *LABELS)}, 'bootstrap_draws': BOOTSTRAP_DRAWS,
               'estimand': 'paired complete cases in the sampled failure queries',
               'overall': summarize(samples, regression=True), 'tertiles': []}
    for group in plan['coverage']:
        data = [row for row in samples if row['tertile'] == group['tertile']]
        summary['tertiles'].append(dict(group, **summarize(data)))
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2)
        handle.write('\n')
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    generate = modes.add_parser('prepare')
    generate.add_argument('--control', type=Path, default=CONTROL)
    generate.add_argument('--candidate', type=Path, default=CANDIDATE)
    generate.add_argument('--calibration-dir', type=Path, default=WINDOW)
    generate.add_argument('--videos-dir', type=Path)
    generate.add_argument('--review-dir', type=Path, default=REVIEW)
    generate.set_defaults(run=prepare)
    evaluate = modes.add_parser('score')
    evaluate.add_argument('--review-dir', type=Path, default=REVIEW)
    evaluate.add_argument('--output', type=Path, required=True)
    evaluate.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
