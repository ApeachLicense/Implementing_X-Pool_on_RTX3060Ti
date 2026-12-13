"""Caption-agreement soft-target pilot on the fixed internal 8K/1K split (seed 24).

Modes
  features  Encode every caption of the 8,000 pilot training videos once with the
            frozen pretrained CLIP text encoder and save the caption bank.
  audit     CPU only. Check that the soft arm sees exactly the batches of
            fifth_clip_s24, then measure the teacher targets on those 1,000
            batches and write samples of the off-diagonal targets for inspection.
  smoke | train | eval
            Same runner and output rules as fourth_pilot.py / fifth_pilot.py.

The control is the existing ``outputs/fifth_clip_s24`` (same order, augmentation,
initialization, optimizer, LR schedule, budget and evaluation).
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import sys
from types import SimpleNamespace

import torch

from config.base_config import (DEFAULT_SOFT_TARGET_ALPHA, DEFAULT_SOFT_TARGET_TEMPERATURE,
                                HF_CLIP_MODEL)
from datasets import fourth_pilot as plan
from measure_training import ROOT
from modules.soft_target import (CaptionBank, batch_relevance, file_sha256, soft_targets)


ARMS = {'soft': (plan.RANDOM, 'soft_target')}
ALPHA = DEFAULT_SOFT_TARGET_ALPHA
TEMPERATURE = DEFAULT_SOFT_TARGET_TEMPERATURE
BANK_DIR = ROOT / 'outputs' / 'sixth_caption_bank'
BANK = BANK_DIR / 'fourth-random_clip-vit-base-patch32.pt'
BANK_SPLITS = (plan.RANDOM, '9k')  # internal pilot (8,000 videos) or official 9K training
RESULTS = ROOT / 'results' / 'sixth_soft_target_20261208'
# Order hash of the published 32,000-pair random pilot (fifth_clip_s24, batch 32).
FIFTH_ORDER_SHA256 = '1393b484c5512397a025928c16b91ef7b1d1fffb94f4f9a93b3d82b016522c3b'
SAMPLE_THRESHOLD = 0.01
SAMPLE_SIZE = 100
G0_TEMPERATURES = (0.02, 0.03, 0.05, 0.07, 0.1)


def g0_temperature(shares):
    if shares[TEMPERATURE] >= 0.02:
        return TEMPERATURE
    for temperature in G0_TEMPERATURES:
        if shares[temperature] >= 0.10:
            return temperature
    raise RuntimeError('No pre-registered temperature satisfies the G0 target-mass threshold')


def pilot_config(**overrides):
    values = dict(dataset_name='MSRVTT', msrvtt_train_file=plan.RANDOM, input_res=224, videos_dir='',
                  seed=plan.SEED, batch_size=plan.BATCH_SIZE, num_epochs=1, eval_batch_size=4,
                  num_workers=0)
    values.update(overrides)
    return SimpleNamespace(**values)


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def bank_file(split):
    if split not in BANK_SPLITS:
        raise ValueError(f'Caption banks exist for {BANK_SPLITS}, not {split}')
    return BANK_DIR / f'{split}_clip-vit-base-patch32.pt'


def build_features(destination=None, clip_path=None, batch_size=256, split=plan.RANDOM):
    """Frozen pretrained CLIP text features for the training videos of one split only."""
    from datasets.msrvtt_dataset import MSRVTTDataset
    from run_training_session import default_asset
    from transformers import CLIPModel, CLIPTokenizer

    destination = Path(destination or bank_file(split))
    if destination.exists():
        raise FileExistsError(f'Caption bank already exists: {destination}')
    clip_path = Path(clip_path or default_asset(HF_CLIP_MODEL))
    if not (clip_path / 'pytorch_model.bin').is_file():
        raise FileNotFoundError(f'CLIP weights not found in {clip_path}')
    dataset = MSRVTTDataset(pilot_config(msrvtt_train_file=split), 'train')
    video_ids = [str(video) for video in dataset.train_vids]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        # The teacher is computed once; use full FP32 matmuls for it.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tokenizer = CLIPTokenizer.from_pretrained(str(clip_path))
    model = CLIPModel.from_pretrained(str(clip_path)).eval().to(device)

    def encode(captions):
        rows = []
        with torch.no_grad():
            for start in range(0, len(captions), batch_size):
                tokens = tokenizer(captions[start:start + batch_size], return_tensors='pt',
                                   padding=True, truncation=True)
                tokens = {key: value.to(device) for key, value in tokens.items()}
                features = model.get_text_features(**tokens).float()
                rows.append((features / features.norm(dim=1, keepdim=True)).cpu())
                if (start // batch_size) % 100 == 0:
                    print(f'encoded {start + len(rows[-1])}/{len(captions)} captions', flush=True)
        return torch.cat(rows)

    metadata = {
        'split': split, 'videos': len(video_ids),
        'clip_model': HF_CLIP_MODEL,
        'clip_weights_sha256': file_sha256(clip_path / 'pytorch_model.bin'),
        'teacher_logit_scale': float(model.logit_scale.exp()),
        'device': str(device), 'tf32': False, 'encode_batch_size': batch_size,
        'torch': str(torch.__version__), 'python': platform.python_version(),
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    bank = CaptionBank.build(dataset.vid2caption, video_ids, encode, metadata)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + '.tmp')
    bank.save(pending)
    pending.replace(destination)
    manifest = dict(metadata, captions=len(bank.captions), dimension=int(bank.features.shape[1]),
                    file=destination.name, sha256=file_sha256(destination))
    write_json(destination.with_suffix('.json'), manifest)
    return manifest


def _quantiles(values):
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]
    return {'mean': sum(ordered) / len(ordered), 'p50': pick(0.5), 'p90': pick(0.9),
            'p99': pick(0.99), 'max': ordered[-1]}


def teacher_statistics(batches, bank, alpha=ALPHA, temperature=TEMPERATURE,
                       threshold=SAMPLE_THRESHOLD, sample_size=SAMPLE_SIZE, seed=plan.SEED,
                       temperature_grid=()):
    """Exact soft targets of the given batches of (video_id, caption) rows."""
    off_mass = {'t2v': [], 'v2t': []}
    teacher_prefers_other = {'t2v': 0, 'v2t': 0}
    rows_with_duplicate = 0
    duplicate_mass = []
    diag_relevance, offdiag_relevance = [], []
    candidates = []
    grid_counts = dict.fromkeys(temperature_grid, 0)
    for step, rows in enumerate(batches, start=1):
        fields = [bank.fields(video, caption) for video, caption in rows]
        batch = {key: torch.stack([item[key] for item in fields]) for key in fields[0]}
        batch['video_id'] = [video for video, _ in rows]
        relevance = batch_relevance(batch)
        t2v, v2t = soft_targets(relevance, alpha, temperature)
        for candidate_temperature in grid_counts:
            candidate_t2v = t2v if candidate_temperature == temperature else soft_targets(
                relevance, alpha, candidate_temperature)[0]
            grid_counts[candidate_temperature] += int(((1 - candidate_t2v.diag()) >= 0.05).sum())
        n = relevance.shape[0]
        eye = torch.eye(n, dtype=torch.bool)
        same = torch.tensor([[a == b for b, _ in rows] for a, _ in rows])
        diag_relevance.extend(relevance.diag().tolist())
        offdiag_relevance.extend(relevance[~eye].tolist())
        off_mass['t2v'].extend((1 - t2v.diag()).tolist())
        off_mass['v2t'].extend((1 - v2t.diag()).tolist())
        teacher_prefers_other['t2v'] += int((relevance.argmax(dim=1) != torch.arange(n)).sum())
        teacher_prefers_other['v2t'] += int((relevance.argmax(dim=0) != torch.arange(n)).sum())
        duplicates = same & ~eye
        for i in duplicates.any(dim=1).nonzero().flatten().tolist():
            rows_with_duplicate += 1
            duplicate_mass.append(float(t2v[i][duplicates[i]].sum()))
        for i, j in ((t2v >= threshold) & ~eye).nonzero().tolist():
            candidates.append({
                'step': step, 'row': i, 'column': j,
                'anchor_video': rows[i][0], 'anchor_caption': rows[i][1],
                'candidate_video': rows[j][0], 'candidate_caption_in_batch': rows[j][1],
                'same_video': int(rows[i][0] == rows[j][0]),
                'relevance': round(float(relevance[i, j]), 6),
                'anchor_own_relevance': round(float(relevance[i, i]), 6),
                't2v_target': round(float(t2v[i, j]), 6),
                'v2t_target': round(float(v2t[i, j]), 6),
                'judgement': '',
            })
    total_rows = len(off_mass['t2v'])
    summary = {
        'alpha': alpha, 'temperature': temperature, 'batches': len(batches), 'rows': total_rows,
        'relevance_diagonal': _quantiles(diag_relevance),
        'relevance_off_diagonal': _quantiles(offdiag_relevance),
        'rows_with_in_batch_duplicate_video': rows_with_duplicate,
        'duplicate_video_t2v_target_mass': _quantiles(duplicate_mass) if duplicate_mass else None,
        f'off_diagonal_pairs_with_t2v_target_ge_{threshold}': len(candidates),
    }
    if grid_counts:
        summary['g0_t2v_share_off_diagonal_mass_ge_0.05'] = {
            candidate: count / total_rows for candidate, count in grid_counts.items()
        }
    for direction, values in off_mass.items():
        summary[f'{direction}_off_diagonal_target_mass'] = _quantiles(values)
        summary[f'{direction}_rows_off_diagonal_mass_ge'] = {
            str(level): sum(v >= level for v in values) / total_rows for level in (0.01, 0.05, 0.1, 0.2)}
        summary[f'{direction}_teacher_argmax_not_paired'] = teacher_prefers_other[direction]
    ranked = sorted(range(len(candidates)), key=lambda k: (-candidates[k]['t2v_target'], k))
    top = [candidates[k] for k in ranked[:sample_size]]
    rest = [candidates[k] for k in sorted(ranked[sample_size:])]
    sampled = random.Random(seed).sample(rest, min(sample_size, len(rest)))
    return summary, top, sorted(sampled, key=lambda row: (row['step'], row['row'], row['column']))


def write_rows(path, rows):
    fields = ['step', 'row', 'column', 'anchor_video', 'anchor_caption', 'candidate_video',
              'candidate_caption_in_batch', 'same_video', 'relevance', 'anchor_own_relevance',
              't2v_target', 'v2t_target', 'judgement']
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(bank_path=BANK, destination=RESULTS / 'teacher_audit'):
    from datasets.data_factory import DataFactory
    from fourth_pilot import audit as order_audit

    orders = order_audit({'clip': (plan.RANDOM, 'clip'), **ARMS})
    if orders['soft']['order_sha256'] != FIFTH_ORDER_SHA256:
        raise RuntimeError('The soft arm order differs from the published fifth_clip_s24 order')
    report = {'order_audit': orders, 'fifth_clip_s24_order_sha256': FIFTH_ORDER_SHA256}
    if not bank_path.is_file():
        report['teacher'] = f'Caption bank missing: run "sixth_pilot.py features" first ({bank_path.name})'
        return report
    if destination.exists():
        raise FileExistsError(f'Teacher audit already exists: {destination}')
    bank = CaptionBank.load(bank_path)
    loader = DataFactory.get_data_loader(pilot_config(), 'train')
    dataset = loader.dataset.dataset
    bank.check_split(dataset.vid2caption, dataset.train_vids)
    batches = [[tuple(dataset.all_train_pairs[index]) for _, index in keys] for keys in loader.batch_sampler]
    summary, top, sampled = teacher_statistics(batches, bank, temperature_grid=(TEMPERATURE, *G0_TEMPERATURES))
    shares = summary['g0_t2v_share_off_diagonal_mass_ge_0.05']
    selected_temperature = g0_temperature(shares)
    if selected_temperature != TEMPERATURE:
        summary, top, sampled = teacher_statistics(batches, bank, temperature=selected_temperature)
    summary['g0_t2v_share_off_diagonal_mass_ge_0.05'] = shares
    summary['g0_selected_temperature'] = selected_temperature
    destination.mkdir(parents=True)
    summary.update(caption_bank_sha256=file_sha256(bank_path), caption_bank_metadata=bank.metadata,
                   sample_rule=f'top {SAMPLE_SIZE} t2v targets, plus {SAMPLE_SIZE} sampled with '
                               f'random.Random({plan.SEED}) from the other pairs with target >= {SAMPLE_THRESHOLD}')
    write_json(destination / 'summary.json', summary)
    write_rows(destination / 'top_targets.csv', top)
    write_rows(destination / 'sampled_targets.csv', sampled)
    report['teacher'] = summary
    return report


def training_options(bank_path=BANK, temperature=TEMPERATURE):
    return {'soft': dict(soft_target_features=bank_path, soft_target_alpha=ALPHA,
                         soft_target_temperature=temperature)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    modes = ['features', 'audit', 'smoke', 'train', 'eval']
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=modes)
    # Read only the mode first so "features --help" shows the feature options.
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('mode', nargs='?', choices=modes)
    known, _ = selector.parse_known_args(argv)
    if known.mode is None:
        parser.parse_args(argv)
    os.chdir(ROOT)
    if known.mode == 'features':
        parser.add_argument('--clip-model-path', type=Path)
        parser.add_argument('--batch-size', type=int, default=256)
        parser.add_argument('--split', choices=BANK_SPLITS, default=plan.RANDOM,
                            help='9k builds the bank for run_training_session.py --loss soft_target')
        args = parser.parse_args(argv)
        # The already-running ten launcher predates the pilot-only decision.
        # Block its next subprocess before any 9K data or weights are loaded.
        status = ROOT / 'outputs/ten_run/status.json'
        if args.split == '9k' and status.exists():
            if json.loads(status.read_text(encoding='utf-8')).get('stage') == 'preparing_9k':
                parser.error('Ten is pilot-only. The 9K feature build is on hold.')
        print(json.dumps(build_features(clip_path=args.clip_model_path, batch_size=args.batch_size,
                                        split=args.split), indent=2))
        return
    if known.mode == 'audit':
        parser.add_argument('--output-dir', type=Path, default=RESULTS / 'teacher_audit')
        args = parser.parse_args(argv)
        print(json.dumps(audit(destination=args.output_dir), ensure_ascii=False, indent=2))
        return
    if known.mode in ('smoke', 'train') and not BANK.is_file():
        parser.error(f'Caption bank missing: run "sixth_pilot.py features" first ({BANK})')
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument('--temperature', type=float, choices=(TEMPERATURE, *G0_TEMPERATURES), default=TEMPERATURE)
    config, argv = options.parse_known_args(argv)
    from fourth_pilot import main as pilot_main
    pilot_main(arms=ARMS, prefix='sixth', description=__doc__,
               training_options=training_options(temperature=config.temperature), argv=argv)


if __name__ == '__main__':
    main()
