"""Recompute the train-only agreement diagnostic without loading review keys or labels."""
import json
from pathlib import Path

import numpy as np

from modules.soft_target import file_sha256
from ninth_diagnosis import gradient, read_capture


def diagnose(folder):
    path = Path(folder)
    digest = file_sha256(path / 'capture.npz')
    if digest != 'd76e2fd9810658d866006f0eebe2ad3b7610e85fa31c4d6b2a8c99a15b586be6':
        raise ValueError('Expected the original frozen ninth training capture')
    data = read_capture(path)
    scale = float(data['logit_scale'])
    total = teacher = agreed = 0.
    teacher_count = agreed_count = 0
    change = []
    for sims, mask, ids in zip(data['cosine'], data['selected'], data['video_ids']):
        cross = ids[:, None] != ids[None, :]
        best = np.where(cross, sims, -np.inf).argmax(1)
        keep = mask & (np.arange(len(ids))[None, :] == best[:, None])
        logits = sims.astype(np.float64) * scale
        base = gradient(logits, mask, 1.)
        corrected = gradient(logits, keep, .75)
        total += base[~np.eye(len(ids), dtype=bool)].sum()
        teacher += base[mask].sum()
        agreed += base[keep].sum()
        teacher_count += int(mask.sum())
        agreed_count += int(keep.sum())
        change.append(np.linalg.norm(corrected - base) / np.linalg.norm(base))
    return dict(capture_sha256=digest, training_batches=len(change), teacher_count=teacher_count,
                agreement_count=agreed_count, teacher_fraction=float(teacher/total),
                agreement_fraction=float(agreed/total), fraction_of_teacher_mass=float(agreed/teacher),
                mean_relative_logit_gradient_l2=float(np.mean(change)), optimizer_updates=0)


if __name__ == '__main__':
    print(json.dumps(diagnose('outputs/ninth_diagnosis_cpu'), indent=2))
