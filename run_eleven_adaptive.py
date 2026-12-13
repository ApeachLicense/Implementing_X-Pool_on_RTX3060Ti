"""Adaptive cross-attention on the frozen Eleven internal checkpoint only."""
import ctypes
from datetime import datetime
import json
import os
import sys
from time import monotonic

import numpy as np
import torch

import run_eleven as fixed
from compare_pilot_scores import compare
from modules.adaptive_attention import AdaptiveFrameSoftmax
from modules.metrics import sim_matrix_training, t2v_metrics
from modules.soft_target import file_sha256
from modules.training_state import training_directory_lock


PROTOCOL = fixed.RESULTS / 'adaptive_protocol.json'
PLAN = json.loads(PROTOCOL.read_text(encoding='utf-8'))
WORK = fixed.WORK / 'adaptive'
N = fixed.P['queries']


def status(stage, **kwargs):
    entry = dict(stage=stage, updated=datetime.now().astimezone().isoformat(), **kwargs)
    fixed.write_json(WORK / 'status.json', entry)
    print(json.dumps(entry), flush=True)


def load_controls():
    name = PLAN['fixed_run']
    report = json.loads((fixed.RESULTS / (name + '.json')).read_text(encoding='utf-8'))
    if not report['completed'] or report['split'] != 'internal':
        raise ValueError('Expected completed internal fixed controls')
    controls = {}
    for row in report['evaluations']:
        tau = row['tau']
        path = fixed.WORK / name / f'tau_{tau:g}.npz'
        if file_sha256(path) != row['scores_sha256']:
            raise ValueError(f'Control hash mismatch for {tau}')
        with np.load(path, allow_pickle=False) as data:
            controls[tau] = dict(data)
    for tau in (.5, 2):
        for key in ('video_ids', 'queries'):
            np.testing.assert_array_equal(controls[1][key], controls[tau][key])
    return controls


def baseline(evaluator, reference, run):
    """Retain only CLIP features, before pooling and independent of ranks."""
    inputs = []

    def observe(module, args):
        texts, videos = args
        if len(texts) == len(videos) == N:
            inputs.append((texts.detach(), videos.detach()))

    handle = evaluator.model.pool_frames.register_forward_pre_hook(observe)
    try:
        scores, stats = fixed.evaluate(evaluator, reference, 1., run, notify=status)
    finally:
        handle.remove()
    if len(inputs) != 1:
        raise RuntimeError('Expected one full-gallery pool')
    stats['max_reference_error'] = fixed.verify_identity(reference, scores)
    return inputs[0], scores, stats


@torch.no_grad()
def adaptive_scores(pool, texts, videos):
    """Same full-gallery CPU pooling as trainer.validate. No ranks, IDs or labels."""
    pool.eval().cpu()
    attn = pool.cross_attn
    if attn.frame_temperature != 1.0:
        raise ValueError('Routing needs unscaled logits')
    original = attn.frame_softmax
    rule = AdaptiveFrameSoftmax(len(videos)).eval()
    try:
        attn.frame_softmax = rule
        pooled = pool(texts, videos)
        scores = sim_matrix_training(texts, pooled, 'transformer')
    finally:
        attn.frame_softmax = original
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite adaptive cosine')
    return scores, rule


def verify_cells(scores, rule, controls):
    """Independent check against archived constant-temperature matrices."""
    sharp = rule.sharp.T.numpy()
    ent = rule.baseline_entropy.T.numpy()
    np.testing.assert_allclose(ent.diagonal(), controls[1]['entropy'], rtol=0, atol=1e-5)
    # Independent sort, with no index-dependent tie breaking.
    cutoff = np.sort(ent, axis=1)[:, (ent.shape[1]-1)//3]
    np.testing.assert_array_equal(sharp, ent <= cutoff[:, None])
    expected = np.where(sharp, controls[.5]['cosine'], controls[2]['cosine'])
    diff = float(np.max(np.abs(scores.numpy() - expected)))
    if not np.isfinite(diff) or diff > 1e-5:
        raise ValueError(f'Adaptive pooling mismatch: {diff}')
    return diff


def score_and_report(scores, rule, base, run):
    order = scores.argsort(dim=1, descending=True)
    rank = order.argsort(dim=1).diag().numpy() + 1
    top = order[:, 0].numpy()
    sharp = rule.sharp.T.numpy()
    ent = rule.adaptive_entropy.T.numpy()
    candidate = dict(rank=rank, top1_index=top, cosine=scores.numpy(), entropy=ent.diagonal(),
                     video_ids=base['video_ids'], queries=base['queries'])
    paired = compare(base, candidate, fixed.P['bootstrap_draws'], fixed.P['bootstrap_seed'])
    canonical = t2v_metrics(scores[:, None, :])
    for key in ('R1', 'R5', 'R10'):
        if abs(paired[key]['candidate'] - canonical[key]) > 1e-9:
            raise ValueError('Recall differs from canonical evaluator')
    groups = []
    for label, idx in zip(('low', 'middle', 'high'), np.array_split(
            np.argsort(base['entropy'], kind='stable'), 3)):
        before, after = base['rank'][idx], rank[idx]
        groups.append(dict(group=label, n=len(idx), baseline_hits=int((before == 1).sum()),
                           adaptive_hits=int((after == 1).sum()), sharp_gt=int(sharp[idx,idx].sum()),
                           improved=int((after < before).sum()), worse=int((after > before).sum())))
    path = run / 'adaptive.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **candidate, sharp=sharp, baseline_pair_entropy=rule.baseline_entropy.T.numpy(),
                            adaptive_pair_entropy=ent)
    return dict(paired=paired, entropy_groups=groups, scores_sha256=file_sha256(path),
                changed_top1=int((top != base['top1_index']).sum()), pairs=sharp.size,
                sharp_pairs=int(sharp.sum()), sharp_top1=int(sharp[np.arange(N), top].sum()),
                mean_paired_entropy=float(ent.diagonal().mean()))


def run_experiment(run):
    started = monotonic()
    status('preflight', run=run.name)
    controls = load_controls()
    evaluator, reference = fixed.prepare(run)
    features, base, baseline_info = baseline(evaluator, reference, run)
    baseline_info['max_fixed_error'] = fixed.verify_identity(controls[1], base)
    status('adaptive_pooling', run=run.name, pairs=N*N)
    start = monotonic()
    scores, rule = adaptive_scores(evaluator.model.pool_frames, *features)
    pool_seconds = monotonic() - start
    diff = verify_cells(scores, rule, controls)
    report = score_and_report(scores, rule, base, run)
    files = ['run_eleven_adaptive.py', 'run_eleven.py', 'modules/adaptive_attention.py',
             'modules/transformer.py', 'compare_pilot_scores.py', 'results/eleven/protocol.json',
             'results/eleven/adaptive_protocol.json', 'tests/test_eleven_adaptive.py']
    report.update(run=run.name, completed=True, split='internal', optimizer_updates=0,
                  baseline=baseline_info, fixed_cell_max_abs_error=diff,
                  source_sha256={p:file_sha256(fixed.ROOT / p) for p in files},
                  checkpoint_sha256=fixed.P['checkpoint_sha256'], gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), pooling_seconds=round(pool_seconds, 3),
                  total_seconds=round(monotonic()-started, 3))
    destination = fixed.RESULTS / ('adaptive_' + run.name + '.json')
    fixed.write_json(destination, report)
    status('finished', run=run.name, report=destination.relative_to(fixed.ROOT).as_posix(),
           r1=report['paired']['R1'])


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: python run_eleven_adaptive.py')
    os.chdir(fixed.ROOT)
    os.environ.update(TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    WORK.mkdir(exist_ok=True, parents=True)
    with training_directory_lock(fixed.WORK):
        run = WORK / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run.mkdir()
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run_experiment(run)
        except Exception as exc:
            status('failed', run=run.name, error=str(exc))
            raise
        finally:
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
