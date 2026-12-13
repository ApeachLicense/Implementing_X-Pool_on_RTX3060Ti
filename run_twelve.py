"""Internal evaluation B: two interleaved 12-frame views versus their joint 24 frames."""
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
from modules.metrics import sim_matrix_training
from modules.soft_target import file_sha256
from modules.training_state import training_directory_lock
from run_eleven_query import ranked


RESULTS = fixed.ROOT / 'results/twelve'
WORK = fixed.ROOT / 'outputs/twelve'
PROTOCOL = RESULTS / 'protocol.json'
P = json.loads(PROTOCOL.read_text(encoding='utf-8'))


def status(stage, **details):
    data = dict(stage=stage, updated=datetime.now().astimezone().isoformat(), **details)
    fixed.write_json(WORK / 'status.json', data)
    print(json.dumps(data), flush=True)


def interleave(frames):
    if frames.ndim != 3 or frames.shape[1] != 24:
        raise ValueError('Expected 24 temporal positions before splitting')
    return frames[:, ::2], frames[:, 1::2]


@torch.no_grad()
def ensemble(pool, texts, frames):
    if pool.training or pool.cross_attn.frame_temperature != 1.:
        raise ValueError('Use frozen eval-mode pooling at tau=1')
    views = []
    for part in interleave(frames):
        scores = sim_matrix_training(texts, pool(texts, part.contiguous()), 'transformer')
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite view scores')
        views.append(scores.numpy())
    return (views[0] + views[1]) / 2, views


def evaluate(run):
    started = monotonic()
    status('preflight', run=run.name)
    ref = fixed.ROOT / P['reference_24']
    if (file_sha256(ref) != P['reference_24_sha256'] or P['frames'] != 24
            or P['checkpoint_sha256'] != fixed.P['checkpoint_sha256']):
        raise ValueError('Unexpected 24-frame control or checkpoint')
    with np.load(ref, allow_pickle=False) as f:
        archived = dict(f)
    if archived['split'].item() != 'internal' or archived['num_frames'].item() != 24:
        raise ValueError('Expected internal 24-frame control')
    evaluator, base = fixed.prepare(run, frames=24)
    for key in ('queries', 'video_ids'):
        np.testing.assert_array_equal(archived[key], base[key])
    pool = evaluator.model.pool_frames
    retained = []

    def retain(module, inputs):
        texts, frames = inputs
        if len(texts) == len(frames) == 1000:
            retained.append((texts.detach(), frames.detach()))

    handle = pool.register_forward_pre_hook(retain)
    try:
        joint, info = fixed.evaluate(evaluator, base, 1., run, notify=status)
    finally:
        handle.remove()
    info['frames'] = 24
    info['max_reference_error'] = fixed.verify_identity(archived, joint)
    if len(retained) != 1:
        raise RuntimeError('Missing or duplicated full-gallery representations')
    status('two_view_pooling', run=run.name, max_reference_error=info['max_reference_error'])
    start = monotonic()
    scores, views = ensemble(pool.cpu(), *retained[0])
    elapsed = monotonic() - start
    candidate = ranked(scores, joint)
    primary = compare(joint, candidate)
    secondary = compare(base, candidate)
    path = run / 'two_views.npz'
    np.savez_compressed(path, **candidate, odd=views[0], even=views[1])
    files = ['run_twelve.py', 'run_eleven_query.py', 'run_eleven.py', 'modules/transformer.py',
             'modules/metrics.py', 'datasets/video_capture.py', 'compare_pilot_scores.py',
             'results/twelve/protocol.json', 'tests/test_twelve.py']
    report = dict(run=run.name, completed=True, split='internal', optimizer_updates=0,
                  checkpoint_sha256=P['checkpoint_sha256'], torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0), joint=info,
                  vs_joint_24=primary, vs_original_12=secondary,
                  changed_top1_vs_joint=int((candidate['top1_index'] != joint['top1_index']).sum()),
                  changed_top1_vs_original=int((candidate['top1_index'] != base['top1_index']).sum()),
                  view_top1_disagreements=int((views[0].argmax(1) != views[1].argmax(1)).sum()),
                  scores_sha256=file_sha256(path), source_sha256={f:file_sha256(fixed.ROOT/f) for f in files},
                  two_view_pool_seconds=round(elapsed, 3), total_seconds=round(monotonic()-started, 3))
    destination = RESULTS / (run.name + '.json')
    fixed.write_json(destination, report)
    status('finished', run=run.name, report=destination.relative_to(fixed.ROOT).as_posix(),
           vs_joint_24=primary['R1'], vs_original_12=secondary['R1'])


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: python run_twelve.py')
    os.chdir(fixed.ROOT)
    os.environ.update(TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    WORK.mkdir(parents=True, exist_ok=True)
    with training_directory_lock(WORK), training_directory_lock(fixed.WORK):
        run = WORK / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run.mkdir()
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            evaluate(run)
        except Exception as error:
            status('failed', run=run.name, error=str(error))
            raise
        finally:
            if os.name == 'nt':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
