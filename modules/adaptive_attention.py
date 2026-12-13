"""Inference-only frame attention for an entire gallery, with no label inputs."""
import math

import torch
from torch import nn


def entropy_by_pair(weights):
    """[videos, 1, frames, texts] -> [videos, texts], normalized over frames."""
    if weights.ndim != 4 or weights.shape[1] != 1 or weights.shape[2] < 2:
        raise ValueError('Expected a single attention head and at least two frames')
    w = weights[:, 0]
    return -(w * w.clamp_min(1e-30).log()).sum(1) / math.log(w.shape[1])


def lower_third(entropy):
    """Select the bottom third of videos separately for each text, including ties."""
    if entropy.ndim != 2 or not entropy.numel() or not torch.isfinite(entropy).all():
        raise ValueError('Expected a nonempty finite video by text matrix')
    cutoff = entropy.kthvalue((len(entropy) + 2) // 3, dim=0).values
    return entropy <= cutoff[None, :]


class AdaptiveFrameSoftmax(nn.Module):
    """Substitute for the fixed frame softmax during full-gallery evaluation only."""

    def __init__(self, gallery_size):
        super().__init__()
        self.gallery_size = gallery_size
        self.baseline_entropy = self.sharp = self.adaptive_entropy = None

    def forward(self, logits):
        if self.training or logits.shape[0] != self.gallery_size:
            raise ValueError('Adaptive attention requires eval mode and the complete gallery')
        self.baseline_entropy = entropy_by_pair(logits.softmax(2))
        self.sharp = lower_third(self.baseline_entropy)
        tau = torch.where(self.sharp, logits.new_tensor(.5), logits.new_tensor(2.))
        weights = (logits / tau[:, None, None, :]).softmax(2)
        self.adaptive_entropy = entropy_by_pair(weights)
        return weights
