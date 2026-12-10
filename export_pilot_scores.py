"""Export pilot checkpoint scores on internal MSR-VTT or official 1K-A."""
import argparse
import csv
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

from datasets.fourth_pilot import RANDOM, SPLIT_DIR
from measure_training import ROOT
from modules import metrics
from run_training_session import default_asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=(
        'fifth_clip_s24', 'fifth_dcl_s24', 'batch_pilot_b48_s24', 'batch_pilot_b64_s24',
        'sixth_soft_s24',
    ))
    parser.add_argument('destination', type=Path)
    parser.add_argument('--split', choices=('internal', '1ka'), default='internal',
                        help='Evaluation split. Both modes use the original pilot checkpoints.')
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error('Run from the repository root')
    if args.destination.exists():
        parser.error(f'Score file already exists: {args.destination}')
    if args.split == '1ka':
        queries_csv = ROOT / 'data/MSRVTT/MSRVTT_JSFUSION_test.csv'
        eval_split = '9k'
    else:
        queries_csv = SPLIT_DIR / 'validation.csv'
        eval_split = RANDOM
    with queries_csv.open(encoding='utf-8', newline='') as stream:
        queries = list(csv.DictReader(stream))
    video_ids = [row['video_id'] for row in queries]
    if len(video_ids) != 1000 or len(set(video_ids)) != 1000:
        raise ValueError('Expected 1,000 unique query/video pairs on the selected split')

    checkpoint = torch.load(ROOT / 'outputs' / args.experiment / 'checkpoint-epoch1.pth',
                            map_location='cpu')
    settings = checkpoint['training_settings']
    expected_steps = {'batch_pilot_b48_s24': 667, 'batch_pilot_b64_s24': 500}.get(args.experiment, 1000)
    if (checkpoint['epoch'], checkpoint['global_step'], checkpoint['partial_epoch'],
            settings['msrvtt_train_file']) != (1, expected_steps, False, RANDOM):
        raise ValueError('Expected the completed internal pilot checkpoint')
    logit_scale = float(checkpoint['state_dict']['clip.logit_scale'].exp())
    del checkpoint

    original_metrics = metrics.t2v_metrics
    captured = {}

    def capture(sims):
        if sims.shape != (1000, 1, 1000) or not torch.isfinite(sims).all():
            raise ValueError('Unexpected shape or non-finite scores')
        result = original_metrics(sims)
        scores = sims[:, 0, :].cpu()
        order = scores.argsort(dim=1, descending=True)
        ranks = order.argsort(dim=1).diag() + 1
        for k in (1, 5, 10):
            if abs(float(result[f'R{k}']) - 100 * int((ranks <= k).sum()) / 1000) > 1e-9:
                raise ValueError('Exported ranks disagree with canonical metrics')
        best_other = torch.where(order[:, 0] == torch.arange(1000), order[:, 1], order[:, 0])
        captured.update(
            cosine=scores.numpy(), video_ids=np.asarray(video_ids),
            queries=np.asarray([row['sentence'] for row in queries]),
            logit_scale=logit_scale, rank=ranks.numpy(), top1_index=order[:, 0].numpy(),
            gt_minus_best_other=(scores.diag() - scores.gather(1, best_other[:, None]).flatten()).numpy(),
            recall=np.asarray([float(result[f'R{k}']) for k in (1, 5, 10)]),
        )
        return result

    metrics.t2v_metrics = capture
    sys.argv = [
        'test.py', '--exp_name', args.experiment, '--msrvtt_train_file', eval_split,
        '--load_epoch', '1', '--batch_size', '4', '--eval_batch_size', '4', '--num_workers', '2',
        '--seed', '24', '--videos_dir', str(default_asset('data/MSRVTT/vids')),
        '--clip_model_path', str(default_asset('openai/clip-vit-base-patch32')),
        '--huggingface', '--no_tensorboard', '--tb_log_dir', str(args.destination.parent / 'unused_tensorboard'),
    ]
    try:
        runpy.run_path(str(ROOT / 'test.py'), run_name='__main__')
    finally:
        metrics.t2v_metrics = original_metrics
    if not captured:
        raise RuntimeError('The evaluator did not produce scores')
    pending = args.destination.with_suffix('.tmp')
    with pending.open('wb') as stream:
        np.savez_compressed(stream, **captured)
    pending.replace(args.destination)


if __name__ == '__main__':
    main()
