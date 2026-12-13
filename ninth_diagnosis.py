"""Ninth: fixed-checkpoint logit-gradient diagnosis; no backward or optimizer step."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'results/ninth_diagnosis/protocol.json'
DEFAULT_OUT = ROOT / 'outputs/ninth_diagnosis'
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)


def softmax(x, axis):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def select(relevance, ids):
    """Exact eight rule: one cross-video candidate per row, if >= paired affinity."""
    same = ids[:, None] == ids[None, :]
    masked = np.where(same, -np.inf, relevance)
    j = masked.argmax(axis=1)
    i = np.arange(len(ids))
    valid = masked[i, j] >= relevance.diagonal()
    selected = np.zeros_like(same)
    selected[i[valid], j[valid]] = True
    return selected


def gradient(logits, selected, weight):
    """Symmetric CLIP gradient w.r.t. scaled logits, not model parameters."""
    if not 0 <= weight <= 1 or np.any(selected.diagonal()):
        raise ValueError('Invalid attenuation or diagonal mask')
    adjusted = logits.copy()
    adjusted[selected] += np.log(weight) if weight else -np.inf
    n = len(logits)
    return (softmax(adjusted, 1) + softmax(adjusted, 0) - 2 * np.eye(n)) / (2 * n)


def ratio(a, b):
    return float(a / b) if b else None


def cosine(a, b):
    return ratio(np.sum(a * b), np.linalg.norm(a) * np.linalg.norm(b))


def batch_stats(logits, selected, ids):
    n = len(ids)
    off = ~np.eye(n, dtype=bool)
    cross = ids[:, None] != ids[None, :]
    base = gradient(logits, selected, 1)
    masked = np.where(cross, logits, -np.inf)
    hard = np.zeros_like(selected)
    row = np.arange(n)
    valid = cross.any(axis=1)
    hard[row[valid], masked.argmax(axis=1)[valid]] = True
    result = dict(rows=n, selected_pairs=int(selected.sum()),
                  cross_video_pairs=int(cross.sum()),
                  selected_student_top1=int((selected & hard).sum()),
                  selected_mass=float(base[selected].sum()),
                  negative_mass=float(base[off].sum()),
                  cross_video_mass=float(base[cross].sum()),
                  same_video_offdiag_mass=float(base[off & ~cross].sum()),
                  directions={})
    for name, axis in [('t2v', 1), ('v2t', 0)]:
        p = softmax(logits, axis)
        result['directions'][name] = dict(selected_mass=float(p[selected].sum()),
                                         negative_mass=float(p[off].sum()))
    result['sensitivity'] = []
    for w in WEIGHTS:
        g = gradient(logits, selected, w)
        result['sensitivity'].append(dict(
            weight=w, selected_gradient=float(g[selected].sum()),
            unselected_negative_gradient=float(g[off & ~selected].sum()),
            positive_gradient_abs=float(-g.diagonal().sum()),
            relative_l2=ratio(np.linalg.norm(g-base), np.linalg.norm(base)),
            gradient_cosine=cosine(g, base)))
    return result


def capture(out, mode, device_type='cuda'):
    import torch
    from torch.utils.data.dataloader import default_collate
    from transformers import CLIPTokenizer
    from datasets.data_factory import DataFactory
    from datasets import fourth_pilot as plan
    from model.model_factory import ModelFactory
    from modules.grad_cache import split_batch, move_batch
    from modules.loss import ConfidenceNegativeCLIPLoss
    from modules.metrics import sim_matrix_training
    from modules.soft_target import batch_relevance, file_sha256
    from run_training_session import default_asset
    from sixth_pilot import BANK

    started = perf_counter()
    device = torch.device('cuda:0' if device_type == 'cuda' else device_type)
    use_cuda = device.type == 'cuda'
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu for FP32 capture.')
    spec = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    checkpoint_path = ROOT / 'outputs/fifth_clip_s24/checkpoint-last.pth'
    caption_bank_sha256 = file_sha256(BANK)
    checkpoint_sha256 = file_sha256(checkpoint_path)
    if caption_bank_sha256 != spec['caption_bank_sha256']:
        raise ValueError('Caption bank hash differs from eight protocol')
    if checkpoint_sha256 != spec['checkpoint_sha256']:
        raise ValueError('Baseline checkpoint hash differs from published fifth record')
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    settings = checkpoint['training_settings']
    expected = (1, 1000, False, plan.RANDOM, 24, 'clip', 32)
    observed = (checkpoint['epoch'], checkpoint['global_step'], checkpoint['partial_epoch'],
                settings['msrvtt_train_file'], settings['seed'], settings['loss'], settings['batch_size'])
    if observed != expected:
        raise ValueError('Not the fixed fifth_clip_s24 checkpoint')
    cfg = SimpleNamespace(dataset_name='MSRVTT', msrvtt_train_file=plan.RANDOM,
        videos_dir=str(default_asset('data/MSRVTT/vids')), seed=24, batch_size=32,
        num_epochs=1, eval_batch_size=4, num_workers=0, input_res=224, num_frames=12,
        video_sample_type='uniform', loss='negative_weighting', soft_target_features=str(BANK),
        huggingface=True, clip_model_path=str(default_asset('openai/clip-vit-base-patch32')),
        arch='clip_transformer', embed_dim=512, num_mha_heads=1, transformer_dropout=0.3)
    torch.default_generator.manual_seed(24)
    random.seed(24)
    np.random.seed(24)
    if use_cuda:
        torch.cuda.manual_seed_all(24)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    loader = DataFactory.get_data_loader(cfg, 'train')
    order = loader.batch_sampler.order.tolist()
    order_hash = hashlib.sha256(json.dumps(order).encode()).hexdigest()
    exposure = hashlib.sha256()
    for row in loader.dataset.dataset.all_train_pairs:
        exposure.update(json.dumps(row, ensure_ascii=True).encode() + b'\n')
    if (order_hash != spec['order_sha256'] or exposure.hexdigest() != spec['exposure_sha256']
            or loader.batch_sampler.total_batches != 1000):
        raise ValueError('Pilot order or exposure mismatch')
    batches = list(loader.batch_sampler)
    indices = sorted(np.random.default_rng(spec['seed']).choice(
        len(batches), size=spec['sampled_batches'], replace=False).tolist())
    model = ModelFactory.get_model(cfg)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    model.to(device)
    model.train(mode == 'train')
    tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_model_path)
    rule = ConfidenceNegativeCLIPLoss()
    rows = []
    print(f'Capturing {len(indices)} batches on {device}', flush=True)
    with torch.no_grad():
        for number, index in enumerate(indices, start=1):
            batch_started = perf_counter()
            data = default_collate([loader.dataset[key] for key in batches[index]])
            captions = list(data['text'])
            data['text'] = tokenizer(captions, return_tensors='pt', padding=True, truncation=True)
            feats = [model.encode(move_batch(chunk, device)) for chunk in split_batch(data, 4)]
            texts = torch.cat([t for t, _ in feats])
            frames = torch.cat([v for _, v in feats])
            sims = sim_matrix_training(texts, model.pool(texts, frames), cfg.pooling_type)
            teacher = batch_relevance(data, device=sims.device, dtype=sims.dtype)
            selected = rule.weights(sims, data) < 1
            ids = np.asarray(data['video_id'], dtype=str)
            r = teacher.cpu().numpy()
            mask = selected.cpu().numpy()
            scores = sims.cpu().numpy()
            if not np.isfinite(scores).all() or not np.isfinite(r).all():
                raise ValueError(f'Non-finite scores in batch {index}')
            if not np.array_equal(mask, select(r, ids)):
                raise ValueError('Teacher selection disagrees with eight implementation')
            rows.append((scores, r, mask, ids, captions))
            elapsed = perf_counter() - batch_started
            print(f'Captured {number}/{len(indices)} (batch {index}, {elapsed:.1f}s)', flush=True)
    scale = float(model.clip.logit_scale.exp())
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'capture.npz').open('xb') as f:
        np.savez_compressed(f, cosine=np.stack([r[0] for r in rows]),
            relevance=np.stack([r[1] for r in rows]), selected=np.stack([r[2] for r in rows]),
            video_ids=np.stack([r[3] for r in rows]), captions=np.asarray([r[4] for r in rows], dtype=str),
            batch_indices=np.asarray(indices), logit_scale=np.asarray(scale))
    write_json(out / 'capture_manifest.json', dict(checkpoint_sha256=checkpoint_sha256,
        caption_bank_sha256=caption_bank_sha256, mode=mode, seed=spec['seed'], batch_indices=indices,
        batch_count=len(rows), logit_scale=scale, order_sha256=order_hash,
        exposure_sha256=exposure.hexdigest(), torch_version=str(torch.__version__),
        device=str(device), model_dtype=str(next(model.parameters()).dtype),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32 if use_cuda else False,
        tf32_cudnn=torch.backends.cudnn.allow_tf32 if use_cuda else False,
        torch_num_threads=torch.get_num_threads(), wall_time_seconds=round(perf_counter() - started, 3),
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if use_cuda else None,
        optimizer_updates=0, scope='fixed final checkpoint on sampled original training batches'))


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def read_capture(out):
    with np.load(out / 'capture.npz', allow_pickle=False) as f:
        data = dict(f)
    x, r, m, ids = (data[k] for k in ('cosine', 'relevance', 'selected', 'video_ids'))
    if x.shape != (32, 32, 32) or r.shape != x.shape or m.shape != x.shape or ids.shape != (32, 32):
        raise ValueError('Unexpected capture shape')
    if not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError('Non-finite capture')
    scale = float(data['logit_scale'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid logit scale')
    for k in range(len(x)):
        if not np.array_equal(m[k], select(r[k], ids[k])):
            raise ValueError('Mask differs from eight selection')
    return data


def analyze(out):
    data = read_capture(out)
    scale = float(data['logit_scale'])
    batches = [batch_stats(s.astype(np.float64)*scale, m, ids)
               for s,m,ids in zip(data['cosine'], data['selected'], data['video_ids'])]
    total = lambda key: sum(b[key] for b in batches)
    summary = dict(batches=len(batches), rows=total('rows'), selected_pairs=total('selected_pairs'),
        selection_rate=ratio(total('selected_pairs'),total('rows')),
        selected_student_top1_overlap=ratio(total('selected_student_top1'),total('selected_pairs')),
        selected_fraction_negative_gradient=ratio(total('selected_mass'),total('negative_mass')),
        selected_fraction_cross_video_gradient=ratio(total('selected_mass'),total('cross_video_mass')),
        same_video_fraction_negative_gradient=ratio(total('same_video_offdiag_mass'),total('negative_mass')),
        direction_mass={}, sensitivity=[], batch_stats=batches)
    for direction in ('t2v','v2t'):
        summary['direction_mass'][direction] = ratio(
            sum(b['directions'][direction]['selected_mass'] for b in batches),
            sum(b['directions'][direction]['negative_mass'] for b in batches))
    for k,w in enumerate(WEIGHTS):
        stats = [b['sensitivity'][k] for b in batches]
        summary['sensitivity'].append(dict(weight=w,
            selected_gradient_reduction=1-ratio(sum(b['selected_gradient'] for b in stats),
                total('selected_mass')) if total('selected_mass') else None,
            unselected_negative_gradient=sum(b['unselected_negative_gradient'] for b in stats),
            positive_gradient_abs=sum(b['positive_gradient_abs'] for b in stats),
            mean_batch_relative_l2=float(np.mean([b['relative_l2'] for b in stats if b['relative_l2'] is not None]))
                if any(b['relative_l2'] is not None for b in stats) else None,
            mean_batch_gradient_cosine=float(np.mean([b['gradient_cosine'] for b in stats if b['gradient_cosine'] is not None]))
                if any(b['gradient_cosine'] is not None for b in stats) else None))
    write_json(out / 'gradient_summary.json', summary)


def prepare_review(out):
    """Blind candidate sample: teacher-selected and unselected student-hard pairs."""
    data = read_capture(out)
    selected, hard = {}, {}
    for k,(s,m,ids,txt) in enumerate(zip(data['cosine'], data['selected'],data['video_ids'],data['captions'])):
        cross = ids[:,None] != ids[None,:]
        g = gradient(s.astype(np.float64)*float(data['logit_scale']),m,1)
        for i in range(len(ids)):
            for j in np.flatnonzero(m[i]):
                key = (str(txt[i]),str(ids[j]))
                selected.setdefault(key, dict(batch=k,row=i,col=int(j),group='teacher_selected',mass=float(g[i,j])))
            choices = np.flatnonzero(cross[i] & ~m[i])
            if len(choices):
                j = choices[np.argmax(s[i,choices])]
                key = (str(txt[i]),str(ids[j]))
                hard.setdefault(key, dict(batch=k,row=i,col=int(j),group='student_hard_unselected',mass=float(g[i,j])))
    hard = {key:value for key,value in hard.items() if key not in selected}
    rng = np.random.default_rng(24)
    chosen = []
    for group in (selected,hard):
        keys = sorted(group)
        for index in rng.choice(len(keys), size=min(40,len(keys)), replace=False):
            key = keys[int(index)]
            chosen.append((key,group[key]))
    chosen = [chosen[int(i)] for i in rng.permutation(len(chosen))]
    key_rows = {}
    with (out / 'blind_review.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['item_id','query','candidate_video_id','judgement'])
        for i,(key,meta) in enumerate(chosen):
            item = 'N%03d' % (i+1)
            writer.writerow([item,key[0],key[1],''])
            key_rows[item]=dict(meta,query=key[0],candidate_video_id=key[1])
    write_json(out / 'review_key.json',key_rows)


def score_review(out):
    data=read_capture(out)
    key=json.loads((out/'review_key.json').read_text(encoding='utf-8'))
    with (out/'blind_review.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=len(key) or {r['item_id'] for r in rows}!=set(key):
        raise ValueError('Review IDs changed')
    groups={}
    oracle=np.zeros_like(data['selected'],dtype=bool)
    for r in rows:
        meta=key[r['item_id']]
        if (r['query'],r['candidate_video_id'])!=(meta['query'],meta['candidate_video_id']):
            raise ValueError('Review content changed')
        label=r['judgement'].strip().lower()
        if label not in ('relevant','irrelevant','uncertain'):
            raise ValueError('Complete every judgement before scoring')
        counts=groups.setdefault(meta['group'],dict(relevant=0,irrelevant=0,uncertain=0))
        counts[label]+=1
        if label=='relevant':
            oracle[meta['batch'],meta['row'],meta['col']]=True
    for counts in groups.values():
        counts['precision_among_decidable']=ratio(counts['relevant'],counts['relevant']+counts['irrelevant'])
    mass=0.0
    change=[]
    for s,m in zip(data['cosine'],oracle):
        z=s.astype(np.float64)*float(data['logit_scale'])
        base=gradient(z,m,1)
        corrected=gradient(z,m,0)
        mass+=float(base[m].sum())
        change.append(ratio(np.linalg.norm(corrected-base),np.linalg.norm(base)))
    write_json(out/'review_summary.json',dict(groups=groups,oracle_removed_pairs=int(oracle.sum()),
        oracle_removed_logit_gradient_mass=mass,oracle_batch_relative_l2=change,
        scope='partial human-labelled probe, not population precision, not retraining or retrieval improvement'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['capture','analyze','prepare-review','score-review'])
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--mode',choices=['train','eval'],default='train')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda',
                        help='Device used by capture (default: cuda)')
    args=parser.parse_args()
    if Path.cwd()!=ROOT:
        parser.error('Run from repository root')
    if args.action=='capture':
        if args.out.exists():
            parser.error('Output directory exists; choose a new --out')
        capture(args.out, args.mode, args.device)
    else:
        {'analyze':analyze,'prepare-review':prepare_review,'score-review':score_review}[args.action](args.out)


if __name__=='__main__':
    main()
