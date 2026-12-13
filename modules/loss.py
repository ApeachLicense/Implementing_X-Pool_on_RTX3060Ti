import math
import torch.nn as nn
import torch
import torch.nn.functional as F
from config.base_config import (Config, DEFAULT_DCL_TAU_PLUS, DEFAULT_SOFT_TARGET_ALPHA,
                                DEFAULT_SOFT_TARGET_TEMPERATURE)
from modules.soft_target import batch_relevance, encode_video_ids, soft_targets

class CLIPLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, sims, logit_scale):
        """
        Inputs: cosine similarities
            sims: n x n (text is dim-0)
            logit_scale: 1 x 1
        """
        logit_scale = logit_scale.exp()
        logits = sims * logit_scale
        
        t2v_log_sm = F.log_softmax(logits, dim=1)
        t2v_neg_ce = torch.diag(t2v_log_sm)
        t2v_loss = -t2v_neg_ce.mean()

        v2t_log_sm = F.log_softmax(logits, dim=0)
        v2t_neg_ce = torch.diag(v2t_log_sm)
        v2t_loss = -v2t_neg_ce.mean()

        return (t2v_loss + v2t_loss) / 2.0


class MarginCLIPLoss(CLIPLoss):
    """Symmetric CLIP loss with a fixed additive cosine margin on positives.

    Training only: retrieval still ranks the unmodified cosine similarities.
    A zero margin delegates to the original implementation exactly.
    """
    def __init__(self, margin=0.02):
        super().__init__()
        if not math.isfinite(margin) or not 0 <= margin < 1:
            raise ValueError('margin must be finite and in [0, 1)')
        self.margin = float(margin)

    def forward(self, sims, logit_scale):
        if sims.ndim != 2 or sims.shape[0] != sims.shape[1] or sims.shape[0] == 0:
            raise ValueError('One positive per row/column requires a nonempty square matrix')
        if self.margin == 0:
            return super().forward(sims, logit_scale)
        diagonal = torch.eye(sims.shape[0], device=sims.device, dtype=sims.dtype)
        return super().forward(sims - self.margin * diagonal, logit_scale)


class SupConCLIPLoss(CLIPLoss):
    """Cross-modal adaptation of SupCon (Khosla et al., NeurIPS 2020, Eq. 2).

    Equal video IDs define positives, including the original paired diagonal.
    Average log-probabilities over positives outside the log, in both directions.
    No extra encoder, projection head, temperature or inference change.
    """
    def forward(self, sims, logit_scale, video_ids=None):
        if sims.ndim != 2 or sims.shape[0] != sims.shape[1] or sims.shape[0] == 0:
            raise ValueError('SupCon requires a nonempty square paired similarity matrix')
        if video_ids is None:
            raise ValueError('SupCon requires video_id for every pair')
        if isinstance(video_ids, torch.Tensor):
            if video_ids.ndim != 1:
                raise ValueError('video_ids must be one-dimensional')
            video_ids = video_ids.detach().cpu().tolist()
        if isinstance(video_ids, (str, bytes)) or len(video_ids) != sims.shape[0]:
            raise ValueError('SupCon requires one video_id per paired row/column')
        if any(value is None for value in video_ids):
            raise ValueError('Missing video_id in SupCon batch')

        # Support string MSR-VTT IDs and numeric IDs without hashing collisions.
        mapping = {}
        encoded = [mapping.setdefault(value, len(mapping)) for value in video_ids]
        if len(mapping) == len(encoded):
            # Exact legacy loss and gradients if there are no extra positives.
            return super().forward(sims, logit_scale)

        ids = torch.tensor(encoded, device=sims.device, dtype=torch.long)
        logits = sims * logit_scale.exp()
        mask = (ids[:, None] == ids[None, :]).to(dtype=logits.dtype)
        target_t2v = mask / mask.sum(dim=1, keepdim=True)
        target_v2t = mask / mask.sum(dim=0, keepdim=True)
        t2v = -(target_t2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        v2t = -(target_v2t * F.log_softmax(logits, dim=0)).sum(dim=0).mean()
        return (t2v + v2t) / 2.0


class DebiasedCLIPLoss(CLIPLoss):
    """Chuang et al. Fig. 3 (M=1), integrated in both CLIP directions."""
    def __init__(self, tau_plus=DEFAULT_DCL_TAU_PLUS):
        super().__init__()
        if not 0 <= tau_plus < 1:
            raise ValueError('DCL tau_plus must be in [0, 1)')
        self.tau_plus = tau_plus

    def _direction(self, logits, scale, diagonal):
        n_negatives = logits.shape[0] - 1
        # The same row offset applies to the positive, negative sum and floor.
        offset = logits.detach().amax(dim=1)
        shifted = logits - offset[:, None]
        positive_logit = shifted.diag()
        positive_mass = positive_logit.exp()
        negative_mass = shifted.masked_fill(diagonal, -math.inf).exp().sum(dim=1)
        estimate = (negative_mass - n_negatives * self.tau_plus * positive_mass) / (1 - self.tau_plus)
        floor = n_negatives * (-scale - offset).exp()
        return ((positive_mass + torch.maximum(estimate, floor)).log() - positive_logit).mean()

    def forward(self, sims, logit_scale):
        if sims.ndim != 2 or sims.shape[0] != sims.shape[1] or sims.shape[0] == 0:
            raise ValueError('DCL requires a nonempty square paired similarity matrix')
        if self.tau_plus == 0 or sims.shape[0] == 1:
            return super().forward(sims, logit_scale)
        scale = logit_scale.exp()
        logits = sims * scale
        diagonal = torch.eye(sims.shape[0], device=sims.device, dtype=torch.bool)
        return (self._direction(logits, scale, diagonal) + self._direction(logits.T, scale, diagonal)) / 2


class SoftTargetCLIPLoss(CLIPLoss):
    """Symmetric CLIP loss with caption-agreement soft targets (see modules/soft_target.py).

    target = (1 - alpha) * one-hot diagonal + alpha * frozen-text-teacher softmax,
    applied to rows (text-to-video) and columns (video-to-text). The teacher only
    uses precomputed features, so it adds no gradient path and no GPU memory.
    Retrieval still ranks the unmodified X-Pool cosine similarities.
    alpha = 0 delegates to the original implementation exactly.
    """
    def __init__(self, alpha=DEFAULT_SOFT_TARGET_ALPHA, temperature=DEFAULT_SOFT_TARGET_TEMPERATURE):
        super().__init__()
        if not 0 <= alpha < 1:
            raise ValueError('Soft-target alpha must be in [0, 1)')
        if not (math.isfinite(temperature) and temperature > 0):
            raise ValueError('Soft-target temperature must be finite and positive')
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def forward(self, sims, logit_scale, relevance=None):
        if sims.ndim != 2 or sims.shape[0] != sims.shape[1] or sims.shape[0] == 0:
            raise ValueError('Soft targets require a nonempty square paired similarity matrix')
        if self.alpha == 0:
            return super().forward(sims, logit_scale)
        if relevance is None or relevance.shape != sims.shape:
            raise ValueError('Soft targets require a relevance matrix shaped like sims')
        target_t2v, target_v2t = soft_targets(relevance.detach().to(sims.dtype), self.alpha, self.temperature)
        logits = sims * logit_scale.exp()
        t2v = -(target_t2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        v2t = -(target_v2t * F.log_softmax(logits, dim=0)).sum(dim=0).mean()
        return (t2v + v2t) / 2.0


class ConfidenceNegativeCLIPLoss(CLIPLoss):
    """Keep one-hot targets and attenuate one teacher-selected cross-video negative per row."""

    def __init__(self, strength=0.25, require_agreement=False):
        super().__init__()
        if not 0 <= strength < 1:
            raise ValueError('Negative attenuation must be in [0, 1)')
        self.strength = strength
        self.require_agreement = require_agreement

    def weights(self, sims, data):
        with torch.no_grad():
            relevance = batch_relevance(data, device=sims.device, dtype=sims.dtype)
            ids = torch.tensor(encode_video_ids(data.get('video_id'), len(sims)), device=sims.device)
            same = ids[:, None] == ids[None, :]
            best_value, best_index = relevance.masked_fill(same, -math.inf).max(dim=1)
            eligible = best_value >= relevance.diag()
            if self.require_agreement:
                # Ten: compare paired column indices before attenuation, on the full
                # batch. No gradient through the teacher or the student's decision.
                student = sims.detach().masked_fill(same, -math.inf).argmax(dim=1)
                eligible = eligible & best_index.eq(student) & ~same.all(dim=1)
            weights = torch.ones_like(sims)
            weights[eligible, best_index[eligible]] = 1 - self.strength
            return weights

    def forward(self, sims, logit_scale, data=None):
        if sims.ndim != 2 or sims.shape[0] != sims.shape[1] or sims.shape[0] == 0:
            raise ValueError('Negative weighting requires a nonempty square paired similarity matrix')
        if self.strength == 0:
            return super().forward(sims, logit_scale)
        logits = sims * logit_scale.exp() + self.weights(sims, data).log()
        return -(F.log_softmax(logits, dim=1).diag().mean() + F.log_softmax(logits, dim=0).diag().mean()) / 2

    @torch.no_grad()
    def audit_gradient(self, sims, logit_scale, data):
        weights = self.weights(sims, data)
        selected = weights < 1
        count = int(selected.sum())
        if not count:
            return {'selected_pairs': 0}
        logits = sims * logit_scale.exp()
        weighted = logits + weights.log()
        before = (logits.softmax(0) + logits.softmax(1))[selected]
        after = (weighted.softmax(0) + weighted.softmax(1))[selected]
        gradient_scale = float(logit_scale.exp()) / (2 * len(sims))
        pairs = selected.nonzero().tolist()
        return {'selected_pairs': count,
                'max_selected_gradient_increase': gradient_scale * float((after - before).max()),
                'mean_gradient_reduction': gradient_scale * float((before - after).mean()),
                'video_pairs': [(data['video_id'][i], data['video_id'][j]) for i, j in pairs]}


def paired_loss(loss_fn, sims, logit_scale, data):
    """Pass metadata only to losses that need it; preserve two-argument losses."""
    if isinstance(loss_fn, SupConCLIPLoss):
        return loss_fn(sims, logit_scale, video_ids=data.get('video_id'))
    if isinstance(loss_fn, SoftTargetCLIPLoss):
        if loss_fn.alpha == 0:
            return loss_fn(sims, logit_scale)
        return loss_fn(sims, logit_scale, batch_relevance(data, device=sims.device, dtype=sims.dtype))
    if isinstance(loss_fn, ConfidenceNegativeCLIPLoss):
        return loss_fn(sims, logit_scale, data)
    return loss_fn(sims, logit_scale)


class LossFactory:
    @staticmethod
    def get_loss(config: Config):
        if config.loss == 'clip':
            return CLIPLoss()
        elif config.loss == 'supcon':
            return SupConCLIPLoss()
        elif config.loss == 'dcl':
            return DebiasedCLIPLoss(getattr(config, 'dcl_tau_plus', DEFAULT_DCL_TAU_PLUS))
        elif config.loss == 'soft_target':
            return SoftTargetCLIPLoss(
                getattr(config, 'soft_target_alpha', DEFAULT_SOFT_TARGET_ALPHA),
                getattr(config, 'soft_target_temperature', DEFAULT_SOFT_TARGET_TEMPERATURE))
        elif config.loss == 'negative_weighting':
            return ConfidenceNegativeCLIPLoss()
        elif config.loss == 'agreement':
            return ConfidenceNegativeCLIPLoss(require_agreement=True)
        else:
            raise ValueError(f'Unknown loss: {config.loss}')
