"""Blinded relevance judgements for internal queries where two pilot models disagree at R@1.

build  Take every internal query that exactly one of the two models ranks first. For each,
       keep the top-1 video of the model that missed. Write a shuffled sheet with the query
       text only (no model names, ranks, ground-truth video or candidate captions) and,
       optionally, one contact sheet of six evaluation frames per item. Local only (.cache/).
score  Read the filled sheet and report strict R@1 and lenient (multi-label) Hit@1 on these
       queries, with bounds for "판정 불가". Queries that both models miss are not judged here.

Judgement criterion (fixed before judging): does the main content of the video match the query?
Labels: 관련 / 비관련 / 판정 불가 (relevant / irrelevant / unsure are accepted too).
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import textwrap

import numpy as np


LABELS = {'관련': 'relevant', 'relevant': 'relevant', '비관련': 'irrelevant', 'irrelevant': 'irrelevant',
          '판정 불가': 'unsure', '판정불가': 'unsure', 'unsure': 'unsure'}
CRITERION = 'Does the main content of the video match the query? (영상의 주요 내용이 질의와 부합하는가)'
POSITIONS = (0, 2, 4, 6, 8, 11)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_scores(path):
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def discordant_items(control, candidate, seed=24):
    """One item per R@1-discordant query: (query, top-1 video of the model that missed)."""
    for key in ('video_ids', 'queries'):
        if not np.array_equal(control[key], candidate[key]):
            raise ValueError(f'The two score files use different {key}')
    video_ids, queries = control['video_ids'], control['queries']
    control_hit, candidate_hit = control['rank'] == 1, candidate['rank'] == 1
    items = []
    for query in np.flatnonzero(control_hit != candidate_hit).tolist():
        missed = 'control' if candidate_hit[query] else 'candidate'
        top1 = int((control if missed == 'control' else candidate)['top1_index'][query])
        if top1 == query:
            raise ValueError(f'Query {query}: the missing model ranks its own video first')
        items.append({
            'query_index': query, 'query': str(queries[query]), 'query_video': str(video_ids[query]),
            'video': str(video_ids[top1]), 'returned_by': missed,
            'outcome': 'candidate_gained' if candidate_hit[query] else 'candidate_lost',
        })
    random.Random(seed).shuffle(items)
    for number, item in enumerate(items, start=1):
        item['item'] = f'{number:03d}'
    return items


def render_item(item, frames, indices, destination):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font, small = ImageFont.truetype('arial.ttf', 17), ImageFont.truetype('arial.ttf', 14)
    except OSError:
        font = small = ImageFont.load_default()
    image = Image.new('RGB', (1240, 300), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((14, 10), f'Item {item["item"]}', font=font, fill='black')
    draw.multiline_text((14, 36), textwrap.fill('Query: ' + item['query'], 112), font=font, fill='black', spacing=4)
    for column, position in enumerate(POSITIONS):
        array = (frames[position].permute(1, 2, 0).numpy() * 255).round().astype('uint8')
        thumb = Image.fromarray(array)
        thumb.thumbnail((196, 160))
        x = 14 + column * 204
        image.paste(thumb, (x + (196 - thumb.width) // 2, 100))
        draw.text((x, 268), f'frame {indices[position]}', font=small, fill='#555555')
    image.save(destination)


def load_display_frames(videos_dir, video):
    """Twelve uniform frames with the evaluation resize/crop; normalization undone for display."""
    import torch
    from datasets.model_transforms import init_transform_dict
    from datasets.video_capture import VideoCapture
    frames, indices = VideoCapture.load_frames_from_video(str(Path(videos_dir) / f'{video}.mp4'), 12, 'uniform')
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    frames = (init_transform_dict(224)['clip_test'](frames) * std + mean).clamp(0, 1)
    return frames, [int(index) for index in indices]


def build(control_path, candidate_path, output_dir, videos_dir=None, seed=24, load_frames=load_display_frames):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Judgement folder already exists: {output_dir}')
    items = discordant_items(load_scores(control_path), load_scores(candidate_path), seed)
    output_dir.mkdir(parents=True)
    with (output_dir / 'sheet.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['item', 'query', 'judgement', 'note'])
        writer.writeheader()
        writer.writerows({'item': item['item'], 'query': item['query'], 'judgement': '', 'note': ''}
                         for item in sorted(items, key=lambda row: row['item']))
    key = {'control_file': Path(control_path).name, 'control_sha256': sha256(control_path),
           'candidate_file': Path(candidate_path).name, 'candidate_sha256': sha256(candidate_path),
           'queries_total': int(len(load_scores(control_path)['rank'])), 'seed': seed,
           'criterion': CRITERION, 'items': items}
    (output_dir / 'key.json').write_text(json.dumps(key, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output_dir / 'README.txt').write_text(
        'Judge each item from frames/item_XXX.png and the query in sheet.csv only.\n'
        'Do not open key.json until every row is judged.\n'
        f'Criterion: {CRITERION}\nLabels: 관련 / 비관련 / 판정 불가\n', encoding='utf-8')
    if videos_dir is not None:
        (output_dir / 'frames').mkdir()
        for item in items:
            frames, indices = load_frames(videos_dir, item['video'])
            render_item(item, frames, indices, output_dir / 'frames' / f'item_{item["item"]}.png')
    return key


def exact_mcnemar(gained, lost):
    total = gained + lost
    if total == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(total, k) for k in range(min(gained, lost) + 1)) / 2 ** total)


def score(key, judgements):
    """judgements: item -> label. Returns strict and lenient Hit@1 differences (candidate − control)."""
    labels = {}
    for item in key['items']:
        raw = (judgements.get(item['item']) or '').strip()
        if raw.lower() not in LABELS and raw not in LABELS:
            raise ValueError(f'Item {item["item"]} has no valid judgement (got {raw!r})')
        labels[item['item']] = LABELS.get(raw, LABELS.get(raw.lower()))
    groups = {}
    for item in key['items']:
        groups.setdefault((item['outcome'], labels[item['item']]), 0)
        groups[(item['outcome'], labels[item['item']])] += 1
    count = lambda outcome, label=None: sum(v for (o, l), v in groups.items()
                                            if o == outcome and (label is None or l == label))
    gained, lost = count('candidate_gained'), count('candidate_lost')
    # Lenient hit: the ground truth is first, or the first video was judged relevant.
    relevant_lost, unsure_lost = count('candidate_lost', 'relevant'), count('candidate_lost', 'unsure')
    relevant_gained, unsure_gained = count('candidate_gained', 'relevant'), count('candidate_gained', 'unsure')
    total = key['queries_total']
    to_pp = lambda value: 100 * value / total
    lenient_gained = gained - relevant_gained          # candidate hit, control top-1 not relevant
    lenient_lost = lost - relevant_lost                # control hit, candidate top-1 not relevant
    return {
        'queries_total': total, 'discordant_queries': gained + lost,
        'judgements': {f'{o}/{l}': v for (o, l), v in sorted(groups.items())},
        'strict_r1': {'candidate_gained': gained, 'candidate_lost': lost,
                      'difference_pp': to_pp(gained - lost), 'exact_mcnemar_p': exact_mcnemar(gained, lost)},
        'lenient_hit1': {
            'unsure_as_irrelevant': {'candidate_gained': lenient_gained, 'candidate_lost': lenient_lost,
                                     'difference_pp': to_pp(lenient_gained - lenient_lost),
                                     'exact_mcnemar_p': exact_mcnemar(lenient_gained, lenient_lost)},
            'difference_pp_bounds': [to_pp(lenient_gained - unsure_gained - lenient_lost),
                                     to_pp(lenient_gained - lenient_lost + unsure_lost)],
        },
        'scope': 'R@1-discordant internal queries only; queries both models miss are not judged, '
                 'so lenient differences ignore relevance changes among those.',
    }


def read_sheet(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return {row['item']: row['judgement'] for row in csv.DictReader(handle)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('build')
    make.add_argument('control', type=Path)
    make.add_argument('candidate', type=Path)
    make.add_argument('--output-dir', type=Path, default=Path('.cache/sixth_discordant_judgements'))
    make.add_argument('--videos-dir', type=Path, help='Render frames from data/MSRVTT/vids (local only)')
    grade = commands.add_parser('score')
    grade.add_argument('folder', type=Path)
    grade.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'build':
        key = build(args.control, args.candidate, args.output_dir, args.videos_dir)
        print(f'{len(key["items"])} items written to {args.output_dir}')
        return
    key = json.loads((args.folder / 'key.json').read_text(encoding='utf-8'))
    result = score(key, read_sheet(args.folder / 'sheet.csv'))
    result.update(control_sha256=key['control_sha256'], candidate_sha256=key['candidate_sha256'],
                  criterion=key['criterion'])
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        if args.output.exists():
            parser.error(f'Output already exists: {args.output}')
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
