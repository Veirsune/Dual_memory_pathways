"""Noisy local evidence within a longer-lived 12AX rule."""
import numpy as np
import torch

from .population import encode, splits as ordinary_splits


def packet(rng):
    cue = int(rng.integers(2))
    query = int(rng.integers(2))
    count = int(rng.integers(3, 5))
    votes = rng.permutation([2+cue]*count + [3-cue]*(5-count)).tolist()
    gap = 2*int(rng.integers(2))
    return votes + [6]*gap + [4+query]


def evidence_block(rng, count=None, rule=None):
    count = int(rng.integers(1, 6)) if count is None else count
    rule = int(rng.integers(2)) if rule is None else rule
    return [rule] + [token for _ in range(count) for token in packet(rng)]


def correct_responses(tokens):
    labels = np.full(len(tokens), -100, dtype=np.int64)
    rule = None
    votes = []
    for position, token in enumerate(tokens):
        if token < 2:
            rule = token
        elif token < 4:
            votes.append(token-2)
        elif token < 6:
            assert rule is not None and len(votes) == 5
            majority = int(sum(votes) >= 3)
            labels[position] = int(rule == majority == token-4)
            votes.clear()
    assert not votes
    return labels


def evidence_split(size, seed, code_seed):
    rng = np.random.default_rng(seed)
    width = 2*(1 + 5*(5+2+1))
    x = np.full((size, width), 6, dtype=np.int64)
    y = np.full_like(x, -100)
    for i in range(size):
        stream = evidence_block(rng) + evidence_block(rng)
        x[i, :len(stream)] = stream
        y[i, :len(stream)] = correct_responses(stream)
    offsets = np.random.default_rng(code_seed).integers(5, size=x.shape)
    return encode(x, offsets), y


def study_splits(spec, device):
    if spec['task'] == 'ordinary':
        return ordinary_splits(spec, device)
    data = []
    for split, code in [('train', 'training_code_seed'), ('validation', 'validation_code_seed')]:
        x, y = evidence_split(spec[split], spec[split+'_seed'], spec[code])
        data.append((torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)))
    return data
