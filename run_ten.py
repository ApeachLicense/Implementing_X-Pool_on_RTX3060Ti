"""Run the ten pilot only. Meeting the statistical threshold does not authorize training."""
import ctypes
from datetime import datetime
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

from compare_pilot_scores import compare
from eight_hubness import CONTROL_SCORES, ROOT
from eight_validate import check_smoke, read_json, save_json, step_log, verify_matched_conditions
from modules.soft_target import file_sha256
from modules.training_state import training_directory_lock
from sixth_pilot import BANK, bank_file
from ten_diagnostic import diagnose


OUT = ROOT / 'outputs'
WORK = OUT / 'ten_run'
RESULTS = ROOT / 'results' / 'ten'
P = read_json(RESULTS / 'protocol.json')
PILOT = OUT / P['candidate']
SMOKE = OUT / (P['candidate'] + '_smoke')
EIGHT = OUT / 'eight_window_20261211_1509' / 'eight_negative_s24_scores.npz'
BASE = ROOT.parent / 'X_Pool_Experiment' / 'outputs'
FINAL = ROOT / '.cache/frame_teacher_20261210_1426'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stage(name, **details):
    record = dict(stage=name, updated=datetime.now().astimezone().isoformat(), **details)
    save_json(WORK / 'status.json', record)
    print(json.dumps(record), flush=True)


def execute(*args, cpu=False, capture=False):
    cmd = [sys.executable, '-B', '-u', *map(str, args)]
    print('Running', *cmd, flush=True)
    env = dict(os.environ)
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    return subprocess.run(cmd, cwd=ROOT, env=env, check=True, encoding='utf-8',
                          stdout=subprocess.PIPE if capture else None).stdout


def save_result(name, result):
    path = RESULTS / name
    if path.exists():
        # paired_bootstrap returns a tuple, but JSON decodes it as a list.
        require(read_json(path) == json.loads(json.dumps(result, allow_nan=False)),
                f'Conflicting result at {path}')
    else:
        save_json(path, result)


def read_scores(path, control=None):
    if control:
        require(file_sha256(path) == P['score_sha256'][control], f'Score hash mismatch: {control}')
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    ranks = data['rank']
    require(ranks.shape == (1000,) and np.isin(ranks, np.arange(1, 1001)).all()
            and data['cosine'].shape == (1000, 1000) and np.isfinite(data['cosine']).all()
            and len(set(data['video_ids'])) == 1000, 'Invalid score file')
    return data


def paired(control, candidate):
    return compare(control, candidate, P['bootstrap_draws'], P['bootstrap_seed'])


def passes_gate(result):
    r = result['R1']
    return (result['queries'] == 1000 and r['gained'] - r['lost'] >= 10
            and r['paired_bootstrap_95ci_pp'][0] > 0)


def all_steps(folder):
    rows = step_log(folder)
    for path in (folder / 'sessions').glob('*/training_steps.csv'):
        rows.extend(step_log(path.parent))
    rows.sort(key=lambda r: int(r['step']))
    require(all(int(row['step']) == i and math.isfinite(float(row['loss']))
                for i, row in enumerate(rows, 1)), f'Missing, repeated or nonfinite steps in {folder}')
    return rows


def check_progress(folder, seed, target, bank_hash):
    state = torch.load(folder / 'checkpoint-last.pth', map_location='cpu')
    settings = state['training_settings']
    step = state['global_step']
    expected = dict(seed=seed, loss='agreement', batch_size=32, grad_cache_chunk_size=4,
                    num_frames=12, soft_target_features_sha256=bank_hash,
                    msrvtt_train_file=P['split'] if target == P['pilot_updates'] else '9k')
    require(all(settings[k] == v for k, v in expected.items()) and 0 < step <= target,
            f'Wrong checkpoint in {folder}')
    if step == target:
        require(not state['partial_epoch'] and state['epoch'] == settings['num_epochs'],
                'Not a final epoch checkpoint')
    return step


def train(folder, seed, target, bank_hash, *args):
    step = check_progress(folder, seed, target, bank_hash) if (folder / 'checkpoint-last.pth').exists() else 0
    while step < target:
        stage('training', experiment=folder.name, previous_step=step, target=target)
        execute(*args)
        monitor = read_json(folder / 'monitor_report.json')
        require(monitor['exit_code'] == 0 and 0 < monitor['gpu_peak_used_mib'] <= 8192,
                'GPU training failure')
        new_step = check_progress(folder, seed, target, bank_hash)
        require(new_step > step and (new_step == target or
                monitor['training_profile']['stop_reason'] == 'time_limit'), 'Unexpected training stop')
        step = new_step


def matched(folder, control, bank_hash, steps, epochs):
    checks = verify_matched_conditions(dict(P, caption_bank_sha256=bank_hash), folder, control, all_steps)
    require(checks['learning_rate_rows_match'] == steps, 'Unexpected step budget')
    for epoch in range(1, epochs + 1):
        def order(directory):
            state = torch.load(directory / f'checkpoint-epoch{epoch}.pth', map_location='cpu')
            require(state['epoch'] == epoch and not state['partial_epoch']
                    and state['global_step'] == steps * epoch // epochs, 'Incomplete epoch')
            return state['data_state']['order'].clone()
        require(torch.equal(order(folder), order(control)), f'Epoch {epoch} order mismatch')
    checks.update(shuffle_epochs_match=epochs, total_pairs=steps*32)
    return checks


def export(folder, split):
    target = WORK / (folder.name + '_scores.npz')
    checkpoint = folder / ('checkpoint-epoch1.pth' if split == 'internal' else 'checkpoint-epoch5.pth')
    digest = file_sha256(checkpoint)
    receipt = target.with_suffix('.json')
    stage('evaluation', experiment=folder.name, split=split)
    if not target.exists():
        execute('export_pilot_scores.py', folder.name, target, '--split', split)
        save_json(receipt, dict(checkpoint_sha256=digest, scores_sha256=file_sha256(target)))
    require(read_json(receipt) == dict(checkpoint_sha256=digest, scores_sha256=file_sha256(target)),
            'Saved scores and checkpoint do not match')
    return read_scores(target), read_json(receipt)


def preflight():
    stage('preflight')
    require(torch.cuda.is_available(), 'CUDA is required')
    require(file_sha256(BANK) == P['caption_bank_sha256'], 'Pilot caption bank mismatch')
    order = json.loads(execute('ten_pilot.py', 'audit', cpu=True, capture=True))['agreement']
    require(all(order[k] == P[k] for k in ('order_sha256', 'exposure_sha256', 'loss'))
            and order['steps'] == P['pilot_updates'] and order['pairs'] == P['expected_pairs'],
            'Pilot exposure, order or budget differs')
    control, eight = read_scores(CONTROL_SCORES, P['control']), read_scores(EIGHT, P['ablation'])
    require(np.array_equal(control['queries'], eight['queries'])
            and np.array_equal(control['video_ids'], eight['video_ids'])
            and (control['rank'] == 1).sum() == 437 and (eight['rank'] == 1).sum() == 434,
            'Unexpected controls')
    require(shutil.disk_usage(OUT).free > 7 * 2**30, 'Not enough disk space for pilot')
    if not (SMOKE / 'checkpoint-last.pth').exists():
        execute('ten_pilot.py', 'smoke', '--arm', 'agreement')
    smoke = check_smoke(P, SMOKE)
    profile = read_json(SMOKE / 'training_profile.json')
    require(profile['settings']['grad_cache_check_recompute']
            and profile['settings']['loss'] == 'agreement' and smoke['pairs'] == 320,
            'Wrong smoke configuration')
    diagnostic = diagnose(OUT / 'ninth_diagnosis_cpu')
    source_files = ('modules/loss.py', 'ten_pilot.py', 'modules/grad_cache.py', 'trainer/trainer.py',
                    'config/all_config.py', 'config/base_config.py', 'run_training_session.py',
                    'ten_diagnostic.py', 'run_ten.py', 'eight_validate.py', 'export_pilot_scores.py',
                    'compare_pilot_scores.py', 'tests/test_ten.py')
    record = dict(smoke=smoke, audit=order, train_diagnostic=diagnostic,
                  source_sha256={name: file_sha256(ROOT / name) for name in source_files},
                  python=sys.version.split()[0], torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0), protocol_sha256=file_sha256(RESULTS / 'protocol.json'))
    # Preserve the initial manifest when applying the pilot-only handoff.
    destination = 'preflight.json'
    if (RESULTS / destination).exists():
        prior = read_json(RESULTS / destination)
        if prior != record:
            current = record['source_sha256']['run_ten.py']
            prior['source_sha256']['run_ten.py'] = current
            for name in ('run_training_session.py', 'tests/test_ten.py'):
                prior['source_sha256'][name] = record['source_sha256'][name]
            require(prior == record, 'Training inputs, methods or protocol changed since launch')
            destination = f'preflight_resume_{current[:12]}.json'
    save_result(destination, record)
    return control, eight


def pilot():
    control, eight = preflight()
    train(PILOT, P['seed'], P['pilot_updates'], P['caption_bank_sha256'],
          'ten_pilot.py', 'train', '--arm', 'agreement', '--hours', '2')
    checks = {name: matched(PILOT, OUT / name, P['caption_bank_sha256'], P['pilot_updates'], 1)
              for name in (P['control'], P['ablation'])}
    scores, receipt = export(PILOT, 'internal')
    primary = paired(control, scores)
    passed = passes_gate(primary)
    # Preserve the legacy result schema. 'advance' records statistical eligibility only.
    save_result('pilot.json', dict(vs_clip=primary, vs_eight=paired(eight, scores),
                matched=checks, advance=passed, **receipt))
    stage('stopped_at_pilot', r1=primary['R1'], meets_threshold=passed, full_training=False)
    return passed


def full():
    stage('preparing_9k')
    bank = bank_file('9k')
    if not bank.exists():
        execute('sixth_pilot.py', 'features', '--split', '9k')
    meta = read_json(bank.with_suffix('.json'))
    digest = file_sha256(bank)
    require(meta['sha256'] == digest and meta['split'] == '9k' and meta['videos'] == 9000
            and meta['clip_weights_sha256'] == read_json(BANK.with_suffix('.json'))['clip_weights_sha256'],
            'Full bank mismatch')
    runs = {}
    for seed in P['full_seeds']:
        folder = OUT / f'ten_full_s{seed}'
        if not folder.exists():
            require(shutil.disk_usage(OUT).free > 15 * 2**30, 'Insufficient space for a full run')
        train(folder, seed, P['full_updates'], digest, 'run_training_session.py',
              '--hours', '7', '--exp-name', folder.name, '--seed', seed,
              '--batch-size', '32', '--grad-cache-chunk-size', '4',
              '--loss', 'agreement', '--soft-target-features', bank)
        runs[str(seed)] = dict(matched=matched(folder, BASE / f'gradcache32_full_s{seed}',
                                               digest, P['full_updates'], P['full_epochs']))
    # No evaluation or early stopping on official scores between seeds.
    for seed, run in runs.items():
        name = f'gradcache32_full_s{seed}'
        baseline = read_scores(FINAL / (name + '_1ka_f12.npz'), name)
        scores, receipt = export(OUT / f'ten_full_s{seed}', '1ka')
        run.update(paired(baseline, scores), **receipt)
    means = {k: float(np.mean([v[k]['difference_pp'] for v in runs.values()])) for k in ('R1','R5','R10')}
    adopt = means['R1'] >= 1 - 1e-9 and all(v['R1']['difference_pp'] > 0 for v in runs.values())
    save_result('final.json', dict(seeds=runs, mean_difference_pp=means, adopt=adopt, bank_sha256=digest))
    stage('finished', mean_difference_pp=means, adopt=adopt)


def main():
    os.chdir(ROOT)
    os.environ.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    WORK.mkdir(exist_ok=True, parents=True)
    with training_directory_lock(WORK):
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            stage('cpu_tests')
            execute('-m', 'unittest', 'discover', '-s', 'tests', '-v', cpu=True)
            pilot()
        except Exception as error:
            stage('failed', previous=read_json(WORK / 'status.json')['stage'], error=str(error))
            raise
        finally:
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    if len(sys.argv) != 1:
        raise SystemExit('Usage: python run_ten.py (fixed protocol, no options)')
    main()
