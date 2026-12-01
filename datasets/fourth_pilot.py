"""Fixed internal pilot batches. Pair indices always refer to the same augmented sample."""
from collections import defaultdict
from pathlib import Path

import torch


SPLIT_DIR = Path(__file__).resolve().parents[1] / 'results/margin_pilot_20261109'
RANDOM = 'fourth-random'
PAIRED = 'fourth-paired'
BATCH_SIZE = 32
STEPS = 1000
SEED = 24


def pilot_order(rows, split, steps=STEPS):
    if split not in (RANDOM, PAIRED):
        raise ValueError(f'Unknown fourth pilot split: {split}')
    generator = torch.Generator().manual_seed(SEED)
    count = steps * BATCH_SIZE
    if steps < 1 or count > len(rows):
        raise ValueError('Pilot exposure exceeds the available training pairs')
    selected = torch.randperm(len(rows), generator=generator)[:count].tolist()
    if split == RANDOM:
        return selected

    # Choose one two-caption video per batch. Sample eligible videos uniformly
    # and use two distinct captions from their already-shuffled occurrences.
    by_video = defaultdict(list)
    for i in selected:
        by_video[rows[i][0]].append(i)
    candidates = []
    for indices in by_video.values():
        first = indices[0]
        for other in indices[1:]:
            if rows[other][1] != rows[first][1]:
                candidates.append((first, other))
                break
    if len(candidates) < steps:
        raise ValueError('Insufficient distinct two-caption videos for the fixed pilot')
    picks = torch.randperm(len(candidates), generator=generator)[:steps].tolist()
    pairs = [candidates[i] for i in picks]
    used = {i for pair in pairs for i in pair}
    fillers = iter(i for i in selected if i not in used)
    order = []
    for first, second in pairs:
        batch = [next(fillers) for _ in range(BATCH_SIZE - 2)]
        batch.insert(0, first)
        batch.insert(BATCH_SIZE // 2, second)
        order.extend(batch)
    return order
