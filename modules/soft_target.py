"""Caption-agreement soft targets for the X-Pool contrastive loss.

MSR-VTT describes every video with about 20 captions. A random in-batch "negative"
video can match the anchor caption as well as the paired video does, but the
CLIP loss gives it zero target mass. This module builds a teacher distribution
from a *frozen* pretrained CLIP text encoder that never sees video pixels and is
never updated:

    rel(i, j) = mean_{c in captions(video j), c != caption i} cos(f(caption i), f(c))
    Q_t2v[i, :] = softmax_j(rel(i, j) / temperature)
    Q_v2t[:, j] = softmax_i(rel(i, j) / temperature)
    target = (1 - alpha) * I + alpha * Q

Leave-one-out (``c != caption i``) only matters when video j is the anchor's own
video (the diagonal or an in-batch duplicate): the anchor's own caption is excluded
so that every entry measures agreement with *other* descriptions of the video.

Features are computed once and stored in a caption bank. Only the videos of the
training split are allowed in the bank, so validation captions cannot leak into
the targets.
"""

import hashlib
import math

import torch


BANK_FORMAT = 'xpool-caption-feature-bank-v1'


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encode_video_ids(video_ids, count):
    """Map arbitrary hashable video IDs to consecutive integers (order of first use)."""
    if video_ids is None:
        raise ValueError('Soft targets require video_id for every pair')
    if isinstance(video_ids, torch.Tensor):
        if video_ids.ndim != 1:
            raise ValueError('video_ids must be one-dimensional')
        video_ids = video_ids.detach().cpu().tolist()
    if isinstance(video_ids, (str, bytes)) or len(video_ids) != count:
        raise ValueError('Soft targets require one video_id per paired row/column')
    mapping = {}
    return [mapping.setdefault(value, len(mapping)) for value in video_ids]


def caption_relevance(caption_features, video_sums, video_counts, same_video):
    """Leave-one-out mean caption cosine between caption i and video j.

    caption_features: B x D, L2-normalized frozen text features of the batch captions
    video_sums: B x D, sum of the normalized features of all captions of video j
    video_counts: B, number of captions of video j
    same_video: B x B bool, True where caption i belongs to video j
    """
    if caption_features.ndim != 2 or caption_features.shape != video_sums.shape:
        raise ValueError('Caption features and video sums must both be B x D')
    if video_counts.shape != (caption_features.shape[0],):
        raise ValueError('One caption count per video is required')
    if same_video.shape != (caption_features.shape[0],) * 2:
        raise ValueError('same_video must be B x B')
    counts = video_counts.to(caption_features.dtype)
    if not torch.all(counts >= 1):
        raise ValueError('Every video needs at least one caption')
    agreement = caption_features @ video_sums.t()
    self_term = (caption_features * caption_features).sum(dim=1, keepdim=True)
    mask = same_video.to(caption_features.dtype)
    remaining = counts[None, :] - mask
    # A video with a single caption has nothing left after removing the anchor.
    # Keep the anchor itself there instead of dividing by zero.
    loo = remaining > 0
    numerator = torch.where(loo, agreement - mask * self_term, agreement)
    denominator = torch.where(loo, remaining, counts[None, :].expand_as(remaining))
    return numerator / denominator


def soft_targets(relevance, alpha, temperature):
    """Return (t2v rows, v2t columns) target matrices; each sums to one."""
    if not 0 <= alpha < 1:
        raise ValueError('Soft-target alpha must be in [0, 1)')
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError('Soft-target temperature must be finite and positive')
    eye = torch.eye(relevance.shape[0], device=relevance.device, dtype=relevance.dtype)
    scaled = relevance / temperature
    q_t2v = torch.softmax(scaled, dim=1)
    q_v2t = torch.softmax(scaled, dim=0)
    return (1 - alpha) * eye + alpha * q_t2v, (1 - alpha) * eye + alpha * q_v2t


def batch_relevance(batch, device=None, dtype=None):
    """Relevance matrix from a collated batch (or chunk) with soft-target fields."""
    for key in ('caption_feature', 'video_caption_sum', 'video_caption_count'):
        if key not in batch:
            raise ValueError(f'Soft targets require {key!r} in the batch; '
                             'build the caption bank and pass --soft_target_features')
    features = batch['caption_feature']
    count = features.shape[0]
    ids = torch.tensor(encode_video_ids(batch.get('video_id'), count), device=device)
    same_video = ids[:, None] == ids[None, :]
    convert = dict(device=device, dtype=dtype or torch.float32)
    return caption_relevance(features.to(**convert), batch['video_caption_sum'].to(**convert),
                             batch['video_caption_count'].to(device=device), same_video)


class CaptionBank:
    """Frozen caption features for exactly one training split."""

    def __init__(self, video_ids, offsets, captions, features, metadata=None):
        if len(offsets) != len(video_ids) + 1 or offsets[0] != 0 or offsets[-1] != len(captions):
            raise ValueError('Caption bank offsets do not match its videos and captions')
        if features.ndim != 2 or features.shape[0] != len(captions):
            raise ValueError('Caption bank needs one feature row per caption')
        if len(set(video_ids)) != len(video_ids):
            raise ValueError('Caption bank repeats a video ID')
        self.video_ids = list(video_ids)
        self.offsets = list(offsets)
        self.captions = list(captions)
        # Store half precision to keep DataLoader worker copies small; all sums and
        # dot products are computed from these exact rounded values in float32.
        self.features = features.to(torch.float16).contiguous()
        self.metadata = dict(metadata or {})
        self.video_index = {video: i for i, video in enumerate(self.video_ids)}
        self.caption_row = {}
        for v, video in enumerate(self.video_ids):
            start, stop = self.offsets[v], self.offsets[v + 1]
            if stop <= start:
                raise ValueError(f'Video {video} has no captions in the bank')
            for row in range(start, stop):
                self.caption_row.setdefault((video, self.captions[row]), row)
        full = self.features.float()
        self.video_sums = torch.stack([full[self.offsets[v]:self.offsets[v + 1]].sum(dim=0)
                                       for v in range(len(self.video_ids))])
        self.video_counts = torch.tensor([self.offsets[v + 1] - self.offsets[v]
                                          for v in range(len(self.video_ids))], dtype=torch.long)

    @classmethod
    def build(cls, vid2caption, video_ids, encode, metadata=None):
        """encode(list_of_captions) -> L2-normalized feature tensor (one row per caption)."""
        offsets, captions = [0], []
        for video in video_ids:
            texts = list(vid2caption[video])
            if not texts:
                raise ValueError(f'Video {video} has no captions')
            captions.extend(texts)
            offsets.append(len(captions))
        features = encode(captions)
        norms = features.float().norm(dim=1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3):
            raise ValueError('Caption features must be L2-normalized')
        return cls(video_ids, offsets, captions, features, metadata)

    def state_dict(self):
        return {
            'format': BANK_FORMAT, 'video_ids': self.video_ids, 'offsets': self.offsets,
            'captions': self.captions, 'features': self.features, 'metadata': self.metadata,
        }

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location='cpu')
        if state.get('format') != BANK_FORMAT:
            raise ValueError(f'Unknown caption bank format in {path}')
        return cls(state['video_ids'], state['offsets'], state['captions'],
                   state['features'], state.get('metadata'))

    def check_split(self, vid2caption, train_video_ids):
        """Fail unless the bank covers exactly this split with the same caption lists."""
        expected = list(train_video_ids)
        if set(expected) != set(self.video_ids) or len(expected) != len(self.video_ids):
            raise ValueError('Caption bank videos differ from the training split '
                             '(validation captions must not enter the soft targets)')
        for video in self.video_ids:
            v = self.video_index[video]
            if self.captions[self.offsets[v]:self.offsets[v + 1]] != list(vid2caption[video]):
                raise ValueError(f'Caption bank captions differ for {video}')

    def fields(self, video, caption):
        """Per-pair tensors returned by the dataset and collated into the batch."""
        try:
            row = self.caption_row[(video, caption)]
        except KeyError as error:
            raise KeyError(f'Caption of {video} is not in the caption bank') from error
        v = self.video_index[video]
        return {
            'caption_feature': self.features[row].float(),
            'video_caption_sum': self.video_sums[v].clone(),
            'video_caption_count': self.video_counts[v].clone(),
        }
