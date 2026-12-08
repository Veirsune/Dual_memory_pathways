"""Core 12AX streams. Only the six displayed symbols go into a model."""
from itertools import product

import numpy as np

HOLD = 3
MAX_TOKENS = 2 * (1 + 2 * 9)
CONDITIONS = np.array(list(product(range(2), repeat=3)), dtype=np.int64)


def block(rng, count=None, rule=None):
    rule = int(rng.integers(2)) if rule is None else rule
    count = int(rng.integers(1, 10)) if count is None else count
    cues = rng.integers(2, 4, size=count)
    probes = rng.integers(4, 6, size=count)
    return [rule, *np.stack((cues, probes), axis=1).ravel().tolist()]


def training_set(size, seed):
    rng = np.random.default_rng(seed)
    tokens = np.full((size, MAX_TOKENS), 6, dtype=np.int64)
    labels = np.full_like(tokens, -100)
    for i in range(size):
        stream = block(rng) + block(rng)
        tokens[i, :len(stream)] = stream
        for pos, symbol in enumerate(stream):
            if symbol < 2:
                rule = symbol
            elif symbol >= 4:
                labels[i, pos] = int(rule == stream[pos-1]-2 == symbol-4)
    return tokens, labels


def factorial(histories, seed, lag):
    rng = np.random.default_rng(np.random.SeedSequence([seed, lag]))
    tokens = np.full((histories, 8, MAX_TOKENS), 6, dtype=np.int64)
    last = np.empty((histories, 8), dtype=np.int64)
    for i in range(histories):
        prefix = block(rng)
        intervening = block(rng, lag, rule=0)[1:]
        for j, (rule, cue, probe) in enumerate(CONDITIONS):
            stream = [*prefix, rule, *intervening, 2+cue, 4+probe]
            tokens[i, j, :len(stream)] = stream
            last[i, j] = len(stream)-1
    return tokens.reshape(-1, MAX_TOKENS), last.ravel()


def score_choices(prediction):
    """One paired observation per background, independent of target prevalence."""
    prediction = prediction.reshape(-1, 2, 2, 2)
    target = (CONDITIONS[:,0] == CONDITIONS[:,1]) & (CONDITIONS[:,1] == CONDITIONS[:,2])
    target = target.reshape(2, 2, 2)
    correct = prediction == target[None]
    rule_pairs = [correct[:, :, j, j].all(1) for j in range(2)]
    local_pairs = [correct[:, j, :, j].all(1) for j in range(2)]
    return dict(all_eight=correct.all(axis=(1,2,3)),
                balanced=(correct[:,target].mean(1)+correct[:,~target].mean(1))/2,
                rule_pair=np.mean(rule_pairs, axis=0), cue_pair=np.mean(local_pairs, axis=0))
