"""Audit, smoke-test, train or evaluate a fixed internal X-Pool pilot arm."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from datasets import fourth_pilot as plan
from datasets.data_factory import DataFactory
from measure_training import ROOT, run_training
from modules.training_state import training_directory_lock
from run_training_session import default_asset, select_checkpoint


ARMS = {'A': (plan.RANDOM, 'clip'), 'B': (plan.PAIRED, 'clip'), 'C': (plan.PAIRED, 'supcon')}


def audit(arms=ARMS, batch_sizes=None):
    batch_sizes = batch_sizes or {}
    report = {}
    orders = {}
    for arm, (split, loss) in arms.items():
        config = SimpleNamespace(dataset_name='MSRVTT', msrvtt_train_file=split, input_res=224,
                                 videos_dir='', seed=plan.SEED, batch_size=batch_sizes.get(arm, plan.BATCH_SIZE), num_epochs=1,
                                 eval_batch_size=4, num_workers=0)
        loader = DataFactory.get_data_loader(config, 'train')
        dataset = loader.dataset.dataset
        valid = DataFactory.get_data_loader(config, 'test').dataset.test_df
        train_ids = set(dataset.train_vids)
        valid_ids = set(valid.video_id)
        with (ROOT / 'data/MSRVTT/MSRVTT_JSFUSION_test.csv').open(encoding='utf-8') as handle:
            official_ids = {row['video_id'] for row in csv.DictReader(handle)}
        if (len(train_ids) != 8000 or len(valid) != 1000 or len(valid_ids) != 1000
                or train_ids & valid_ids or (train_ids | valid_ids) & official_ids):
            raise RuntimeError('Internal split failed the video ID audit')
        order = loader.batch_sampler.order.tolist()
        expected_steps = math.ceil(plan.STEPS * plan.BATCH_SIZE / config.batch_size)
        if len(loader) != expected_steps or sorted(order) != list(range(plan.STEPS * plan.BATCH_SIZE)):
            raise RuntimeError('Invalid pilot budget or repeated pair index')
        h = hashlib.sha256()
        for row in dataset.all_train_pairs:
            h.update(json.dumps(row, ensure_ascii=True).encode() + b'\n')
        extra = duplicate_batches = 0
        for keys in loader.batch_sampler:
            rows = [dataset.all_train_pairs[index] for _, index in keys]
            counts = Counter(video for video, _ in rows)
            extra += sum(n for n in counts.values() if n > 1)
            duplicate_batches += len(counts) < len(rows)
            if split == plan.PAIRED:
                first, second = rows[0], rows[plan.BATCH_SIZE // 2]
                if first[0] != second[0] or first[1] == second[1]:
                    raise RuntimeError('Missing designated cross-chunk caption pair')
        report[arm] = dict(loss=loss, steps=len(loader), pairs=len(order), extra_positive_rows=extra,
                           duplicate_batches=duplicate_batches, exposure_sha256=h.hexdigest(),
                           order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest())
        order_hash = report[arm]['order_sha256']
        if orders.setdefault(split, order_hash) != order_hash:
            raise RuntimeError(f'Arms using {split} have mismatched orders')
    if len({row['exposure_sha256'] for row in report.values()}) != 1:
        raise RuntimeError('Arms have different training exposures')
    return report


def main(arms=ARMS, prefix='fourth', description=__doc__, batch_sizes=None, training_options=None, argv=None):
    batch_sizes = batch_sizes or {}
    training_options = training_options or {}
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('mode', choices=['audit', 'smoke', 'train', 'eval'])
    parser.add_argument('--arm', choices=arms)
    parser.add_argument('--hours', type=float, default=0, help='Optional train-session time limit')
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    if not math.isfinite(args.hours) or args.hours < 0 or (args.hours and args.mode != 'train'):
        parser.error('--hours must be finite, nonnegative and used with train')
    if args.mode == 'audit':
        print(json.dumps(audit(arms, batch_sizes), indent=2))
        return
    if not args.arm:
        parser.error('--arm is required for GPU runs')
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA is required for this pilot')
    split, loss = arms[args.arm]
    batch_size = batch_sizes.get(args.arm, plan.BATCH_SIZE)
    total_steps = math.ceil(plan.STEPS * plan.BATCH_SIZE / batch_size)
    smoke = args.mode == 'smoke'
    name = f'{prefix}_{args.arm}_s{plan.SEED}' + ('_smoke' if smoke else '')
    output = ROOT / 'outputs' / name
    videos = default_asset('data/MSRVTT/vids')
    clip = default_asset('openai/clip-vit-base-patch32')
    if not videos.is_dir() or not (clip / 'pytorch_model.bin').is_file():
        parser.error('Expected local MSR-VTT videos and CLIP weights in this checkout or sibling xpool')
    output.mkdir(parents=True, exist_ok=True)
    with training_directory_lock(output, '.session.lock'):
        checkpoint = select_checkpoint(output, None)
        step = 0
        if checkpoint:
            state = torch.load(checkpoint, map_location='cpu')
            step = state['global_step']
            settings = state['training_settings']
            if (settings['msrvtt_train_file'], settings['loss'], settings['batch_size']) != (split, loss, batch_size):
                raise RuntimeError('Checkpoint belongs to another pilot arm')
            finished = step == total_steps and state['epoch'] == 1 and not state['partial_epoch']
            del state
        else:
            finished = False
        if args.mode == 'eval':
            if not finished:
                parser.error(f'Internal evaluation requires the completed {total_steps}-step pilot checkpoint')
            log = output / 'internal_eval.log'
            if log.exists():
                print(log.read_text(encoding='utf-8')[-600:])
                return
            cmd = [sys.executable, '-u', 'test.py', '--exp_name', name, '--msrvtt_train_file', split,
                   '--load_epoch', '1', '--batch_size', '4', '--eval_batch_size', '4', '--num_workers', '2',
                   '--seed', '24', '--videos_dir', str(videos), '--clip_model_path', str(clip),
                   '--huggingface', '--no_tensorboard']
            pending = output / 'internal_eval.pending.log'
            with pending.open('w', encoding='utf-8') as handle:
                subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, check=True,
                               env=dict(os.environ, PYTHONUTF8='1'))
            pending.replace(log)
            print(log.read_text(encoding='utf-8')[-600:])
        elif finished or (smoke and step == 10):
            print(f'{name} already completed at step {step}')
        else:
            result = run_training(name, batch_size, args.hours * 3600, 10 - step if smoke else 0, checkpoint,
                                  videos_dir=videos, clip_model_path=clip, grad_cache_chunk_size=4,
                                  check_recompute=smoke, seed=plan.SEED, loss=loss, pilot_split=split,
                                  **training_options.get(args.arm, {}))
            print(json.dumps(result, indent=2))
            raise SystemExit(result['exit_code'])


if __name__ == '__main__':
    main()
