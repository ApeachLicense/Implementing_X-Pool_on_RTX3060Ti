"""Verify the eight smoke, then run one bounded pilot and its paired evaluation."""
import argparse
import csv
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from eight_hubness import CONTROL_SCORES, RESULTS, ROOT


SMOKE = ROOT / 'outputs' / 'eight_negative_s24_smoke'
PILOT = ROOT / 'outputs' / 'eight_negative_s24'
CONTROL = ROOT / 'outputs' / 'fifth_clip_s24'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def run(*args, **options):
    print('Running', *args, flush=True)
    return subprocess.run([sys.executable, '-u', *args], cwd=ROOT, check=True, **options)


def step_log(folder):
    with (folder / 'training_steps.csv').open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def check_smoke(protocol, folder=SMOKE):
    import torch

    monitor = read_json(folder / 'monitor_report.json')
    profile = monitor['training_profile']
    steps = protocol['smoke_updates']
    rows = step_log(folder)
    log = (folder / 'training.log').read_text(encoding='utf-8')
    audit = [json.loads(line.removeprefix('negative_weight_audit ')) for line in log.splitlines()
             if line.startswith('negative_weight_audit ')]
    selected = sum(row['selected_pairs'] for row in audit)
    active = [row for row in audit if row['selected_pairs']]
    if not (monitor['exit_code'] == 0 and profile['global_step'] == steps and len(rows) == steps
            and all(math.isfinite(float(row['loss'])) for row in rows)
            and [row['step'] for row in audit] == list(range(1, steps + 1)) and selected
            and all(row['max_selected_gradient_increase'] <= 1e-8 for row in active)
            and all(row['mean_gradient_reduction'] > 0 for row in active)
            and all(a != b for row in active for a, b in row['video_pairs'])
            and monitor['gpu_samples'] and 0 < monitor['gpu_peak_used_mib'] <= 8192
            and profile['settings']['soft_target_features_sha256'] == protocol['caption_bank_sha256']):
        raise RuntimeError('The 10-step smoke did not satisfy the weighting, replay, or VRAM checks')
    checkpoint = torch.load(folder / 'checkpoint-last.pth', map_location='cpu')
    if checkpoint['global_step'] != steps or not checkpoint['partial_epoch']:
        raise RuntimeError('Unexpected step-limited checkpoint')
    return {'steps': steps, 'pairs': profile['processed_pairs'], 'downweighted_pairs': selected,
            'active_steps': len(active), 'feature_replay_check': True,
            'peak_device_mib': monitor['gpu_peak_used_mib'],
            'peak_pytorch_allocated_mib': profile['pytorch_memory']['peak_allocated_mib'],
            'checkpoint': 'checkpoint-last.pth', 'wall_time_seconds': monitor['wall_time_seconds']}


def verify_matched_conditions(protocol, pilot=PILOT, baseline=CONTROL, log_reader=step_log):
    candidate = read_json(pilot / 'training_profile.json')
    control = read_json(baseline / 'training_profile.json')
    keys = ('dataset_name', 'msrvtt_train_file', 'num_frames', 'video_sample_type', 'input_res',
            'clip_arch', 'clip_lr', 'noclip_lr', 'warmup_proportion', 'weight_decay', 'pooling_type',
            'transformer_dropout', 'grad_cache_chunk_size', 'accumulation_chunk_size', 'batch_size',
            'num_epochs', 'num_workers', 'seed', 'evals_per_epoch', 'eval_batch_size')
    if (any(control['settings'][key] != candidate['settings'][key] for key in keys)
            or any(control[key] != candidate[key] for key in ('tf32_matmul', 'tf32_cudnn', 'precision'))
            or candidate['settings']['soft_target_features_sha256'] != protocol['caption_bank_sha256']):
        raise RuntimeError('The control and candidate training profiles do not match the protocol')
    control_steps, candidate_steps = log_reader(baseline), log_reader(pilot)
    if len(control_steps) != len(candidate_steps):
        raise RuntimeError('The control and candidate used different update counts')
    for first, second in zip(control_steps, candidate_steps):
        if any(first[key] != second[key] for key in ('step', 'batch_size', 'clip_lr', 'noclip_lr')):
            raise RuntimeError(f"Step schedule differs at step {second['step']}")
    return {'settings_match': True, 'learning_rate_rows_match': len(candidate_steps),
            'processed_pairs': candidate['processed_pairs'],
            'peak_pytorch_allocated_mib': candidate['pytorch_memory']['peak_allocated_mib']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.deadline.utcoffset() is None:
        parser.error('Include a timezone offset in --deadline')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.state_dir / 'status.json'
    status = {'deadline': args.deadline.isoformat()}

    def stage(name, **info):
        status.update(info, stage=name, updated_at=datetime.now(args.deadline.tzinfo).isoformat())
        save_json(status_path, status)

    def seconds_left():
        return (args.deadline - datetime.now(args.deadline.tzinfo)).total_seconds()

    os.environ.update(PYTHONUTF8='1', TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')
    cpu_environment = dict(os.environ, CUDA_VISIBLE_DEVICES='-1')
    keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
    keep_awake(0x80000001)
    try:
        stage('preflight')
        protocol = read_json(RESULTS / 'protocol.json')['negative_weighting']
        smoke = check_smoke(protocol)
        run('-m', 'unittest', 'tests.test_eight_negative', '-v', env=cpu_environment)
        audit = run('eight_pilot.py', 'audit', capture_output=True, encoding='utf-8', env=cpu_environment)
        order = json.loads(audit.stdout)['negative']
        for key in ('order_sha256', 'exposure_sha256'):
            if order[key] != protocol[key]:
                raise RuntimeError(f'{key} differs from fifth_clip_s24')
        save_json(RESULTS / 'negative_weighting_preflight.json', {'smoke': smoke, 'order': order,
                  'cpu_tests_passed': 2})

        # Allow ten minutes for the runner watchdog and five for final save/evaluation.
        hours = (seconds_left() - 900) / 3600
        if hours <= 0:
            raise RuntimeError('Insufficient session time to start the bounded training run')
        stage('training', smoke=smoke, training_time_limit_hours=hours)
        run('eight_pilot.py', 'train', '--arm', 'negative', '--hours', str(hours))
        monitor = read_json(PILOT / 'monitor_report.json')
        profile = monitor['training_profile']
        if profile['global_step'] != protocol['pilot_updates']:
            stage('checkpoint_saved', step=profile['global_step'], stop_reason=profile['stop_reason'])
            return

        matched = verify_matched_conditions(protocol)
        if seconds_left() < 240:
            stage('evaluation_pending', step=profile['global_step'], matched_conditions=matched)
            return
        stage('evaluating', step=profile['global_step'], matched_conditions=matched)
        scores = args.state_dir / 'eight_negative_s24_scores.npz'
        run('export_pilot_scores.py', PILOT.name, str(scores), timeout=max(1, seconds_left() - 15))

        import numpy as np
        from compare_pilot_scores import compare

        with np.load(CONTROL_SCORES) as baseline, np.load(scores) as candidate:
            comparison = compare(dict(baseline), dict(candidate))
        r1 = comparison['R1']
        comparison.update(control=CONTROL.name, candidate=PILOT.name, matched_conditions=matched,
                          gpu_peak_used_mib=monitor['gpu_peak_used_mib'],
                          training_wall_time_seconds=monitor['wall_time_seconds'],
                          advance_to_second_seed=(r1['difference_pp'] >= 1 - 1e-9
                                                  and r1['paired_bootstrap_95ci_pp'][0] > 0))
        save_json(RESULTS / 'negative_weighting_comparison.json', comparison)
        stage('finished', r1=comparison['R1'])
    except Exception as error:
        stage('failed', failed_stage=status['stage'], error=str(error))
        raise
    finally:
        keep_awake(0x80000000)


if __name__ == '__main__':
    main()
