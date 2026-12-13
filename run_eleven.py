"""Three frozen X-Pool evaluations on the internal pilot split, with no training path."""
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from compare_pilot_scores import compare
from datasets.fourth_pilot import RANDOM, SPLIT_DIR
from modules.soft_target import file_sha256
from modules.training_state import training_directory_lock
from run_training_session import default_asset


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'eleven'
WORK = ROOT / 'outputs' / 'eleven'
PROTOCOL = RESULTS / 'protocol.json'
P = json.loads(PROTOCOL.read_text(encoding='utf-8'))
REFERENCE = ROOT / 'outputs/batch_window_20261203_0100/fifth_clip_s24_scores.npz'


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def status(stage, **values):
    info = dict(stage=stage, updated=datetime.now().astimezone().isoformat(), **values)
    print(json.dumps(info), flush=True)
    write_json(WORK / 'status.json', info)


def verify_identity(reference, actual):
    for key in ('video_ids', 'queries', 'rank', 'top1_index'):
        if not np.array_equal(reference[key], actual[key]):
            raise ValueError(f'tau=1 baseline mismatch: {key}')
    diff = float(np.max(np.abs(reference['cosine'] - actual['cosine'])))
    if not math.isfinite(diff) or diff > 1e-5:
        raise ValueError(f'tau=1 score difference {diff}')
    return diff


def paired_entropy(weights):
    # [video, head, frame, query]. Only the paired video is used in this diagnostic.
    n, _, frames, queries = weights.shape
    if queries != n or frames < 2:
        raise ValueError('Expected a square evaluation with multiple frames')
    idx = torch.arange(n, device=weights.device)
    w = weights[idx, :, :, idx].mean(1)
    if not torch.isfinite(w).all() or not torch.allclose(w.sum(1), torch.ones_like(w[:, 0]), atol=1e-5):
        raise ValueError('Invalid frame attention')
    return (-(w * w.clamp_min(1e-30).log()).sum(1) / math.log(frames)).cpu().numpy()


def prepare(run, *, frames=None):
    from config.all_config import AllConfig
    from test import build_evaluator

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    if (P['experiment'], P['split'], P['temperatures']) != ('fifth_clip_s24', RANDOM, [1, .5, 2]):
        raise ValueError('Expected the fixed internal experiment')
    checkpoint = ROOT / 'outputs' / P['experiment'] / 'checkpoint-epoch1.pth'
    if file_sha256(checkpoint) != P['checkpoint_sha256'] or file_sha256(REFERENCE) != P['reference_sha256']:
        raise ValueError('Checkpoint or saved control score hash mismatch')
    state = torch.load(checkpoint, map_location='cpu')
    settings = state['training_settings']
    if (state['epoch'], state['global_step'], state['partial_epoch'], settings['msrvtt_train_file'],
        settings['loss'], settings['seed']) != (P['epoch'], P['training_updates'], False, RANDOM, 'clip', P['seed']):
        raise ValueError('Wrong checkpoint metadata')
    del state
    videos = default_asset('data/MSRVTT/vids')
    clip = default_asset('openai/clip-vit-base-patch32')
    if not (clip / 'pytorch_model.bin').is_file():
        raise FileNotFoundError(clip)
    old = sys.argv
    sys.argv = ['test.py', '--exp_name', P['experiment'], '--msrvtt_train_file', RANDOM,
                '--load_epoch', '1', '--batch_size', '4', '--eval_batch_size', str(P['eval_batch']),
                '--num_frames', str(P['frames'] if frames is None else frames),
                '--video_sample_type', 'uniform', '--num_workers', '2',
                '--seed', str(P['seed']), '--videos_dir', str(videos), '--clip_model_path', str(clip),
                '--huggingface', '--no_tensorboard', '--tb_log_dir', str(run / 'unused_tensorboard')]
    try:
        evaluator = build_evaluator(AllConfig())
    finally:
        sys.argv = old
    df = evaluator.valid_data_loader.dataset.test_df
    ids = np.asarray(df.video_id.tolist())
    queries = np.asarray(df.sentence.tolist())
    train = set((SPLIT_DIR / 'train_video_ids.txt').read_text().splitlines())
    if len(train) != 8000 or len(ids) != P['queries'] or len(set(ids)) != len(ids) or set(ids) & train:
        raise ValueError('Internal split failed validation')
    if not all((videos / (vid + '.mp4')).is_file() for vid in ids):
        raise FileNotFoundError('Incomplete internal video set')
    with np.load(REFERENCE, allow_pickle=False) as source:
        ref = dict(source)
    if not np.array_equal(ids, ref['video_ids']) or not np.array_equal(queries, ref['queries']):
        raise ValueError('Validation query order mismatch')
    return evaluator, ref


def evaluate(evaluator, reference, tau, run, *, notify=status):
    n = P['queries']
    attn = evaluator.model.pool_frames.cross_attn
    attn.set_eval_temperature(tau)
    evaluator.window_metric.clear()
    saved = {}
    original = evaluator.metrics
    progress = 0

    def observe(module, inputs, weights):
        nonlocal progress
        if weights.shape == (n, 1, evaluator.config.num_frames, n):
            if 'entropy' in saved:
                raise RuntimeError('Unexpected second full pooling')
            saved['entropy'] = paired_entropy(weights)
        elif weights.is_cuda:
            progress += weights.shape[0]
            if progress == P['eval_batch'] or progress % 100 == 0:
                notify('gpu_evaluation', run=run.name, tau=tau, encoded=progress, total=n,
                       gpu=torch.cuda.get_device_name(0), allocated_mib=torch.cuda.memory_allocated() // 2**20)

    def capture(sims):
        if sims.shape != (n, 1, n) or not torch.isfinite(sims).all():
            raise ValueError('Invalid evaluation scores')
        metrics = original(sims)
        matrix = sims[:, 0, :].cpu()
        order = matrix.argsort(dim=1, descending=True)
        ranks = order.argsort(dim=1).diag() + 1
        for k in (1, 5, 10):
            if abs(metrics[f'R{k}'] - 100 * int((ranks <= k).sum()) / n) > 1e-9:
                raise RuntimeError('Rank mismatch with original evaluator')
        saved.update(cosine=matrix.numpy(), rank=ranks.numpy(), top1_index=order[:, 0].numpy(),
                     video_ids=reference['video_ids'], queries=reference['queries'], tau=tau)
        return metrics

    notify('starting_evaluation', run=run.name, tau=tau)
    torch.cuda.reset_peak_memory_stats()
    hook = attn.frame_softmax.register_forward_hook(observe)
    evaluator.metrics = capture
    start = monotonic()
    try:
        evaluator.validate()
    finally:
        hook.remove()
        evaluator.metrics = original
        attn.set_eval_temperature(1.)
    if progress != n or 'entropy' not in saved or 'rank' not in saved:
        raise RuntimeError('Incomplete GPU evaluation or missing full attention')
    duration = monotonic() - start
    target = run / f'tau_{tau:g}.npz'
    with target.open('xb') as f:
        np.savez_compressed(f, **saved)
    stats = dict(tau=tau, elapsed_seconds=round(duration, 3), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 scores_sha256=file_sha256(target), entropy_mean=float(saved['entropy'].mean()),
                 entropy_median=float(np.median(saved['entropy'])),
                 recall={f'R{k}': 100*int((saved['rank'] <= k).sum())/n for k in (1, 5, 10)})
    return saved, stats


def analyze(base, candidate, tau):
    delta = candidate['entropy'] - base['entropy']
    if not np.isfinite(delta).all() or np.any(delta * np.sign(tau-1) < -1e-5):
        raise ValueError('Unexpected entropy change under temperature scaling')
    comparison = compare(base, candidate, P['bootstrap_draws'], P['bootstrap_seed'])
    groups = []
    for i in np.array_split(np.argsort(base['entropy'], kind='stable'), 3):
        change = base['rank'][i] - candidate['rank'][i]
        groups.append(dict(n=len(i), mean_entropy_delta=float(delta[i].mean()),
                           improved_rank=int((change > 0).sum()), worse_rank=int((change < 0).sum()),
                           baseline_hits=int((base['rank'][i] == 1).sum()),
                           candidate_hits=int((candidate['rank'][i] == 1).sum())))
    comparison.update(changed_top1=int((candidate['top1_index'] != base['top1_index']).sum()),
                      baseline_entropy_tertiles_low_to_high=groups)
    return comparison


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: python run_eleven.py')
    os.chdir(ROOT)
    os.environ.update(TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    WORK.mkdir(exist_ok=True)
    with training_directory_lock(WORK):
        run = WORK / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run.mkdir()
        report = RESULTS / (run.name + '.json')
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            status('preflight', run=run.name)
            evaluator, ref = prepare(run)
            sources = ['run_eleven.py', 'modules/transformer.py', 'test.py', 'compare_pilot_scores.py',
                       'results/eleven/protocol.json']
            summary = dict(run=run.name, split='internal', optimizer_updates=0, completed=False,
                           source_sha256={p: file_sha256(ROOT / p) for p in sources},
                           torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0), evaluations=[])
            for tau in P['temperatures']:
                scores, stats = evaluate(evaluator, ref, tau, run)
                if tau == 1:
                    stats['control_max_abs_diff'] = verify_identity(ref, scores)
                    baseline = scores
                else:
                    stats['vs_tau_1'] = analyze(baseline, scores, tau)
                summary['evaluations'].append(stats)
                write_json(report, summary)
                status('evaluated', run=run.name, tau=tau, recall=stats['recall'])
            summary['completed'] = True
            write_json(report, summary)
            status('finished', run=run.name, report=report.relative_to(ROOT).as_posix())
        except Exception as exc:
            status('failed', run=run.name, error=str(exc))
            raise
        finally:
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
