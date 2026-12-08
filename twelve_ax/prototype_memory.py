"""Initialize event detectors from groups of raw, unlabelled training observations."""
from itertools import permutations

import numpy as np
import torch

from .population import population_model


FAMILIES = {'prototype_hold': 'event_hold', 'prototype_recent': 'event_recent'}


def event_centers(frames):
    """Group unique nonempty binary patterns by mutually nearest Hamming neighbours."""
    channels = frames.shape[-1]
    patterns = np.unique(np.asarray(frames).reshape(-1, channels), axis=0)
    patterns = patterns[patterns.any(axis=1)]
    if len(patterns) < 2 or not np.isin(patterns, [0, 1]).all():
        raise ValueError('Expected multiple distinct nonzero binary training patterns')
    distances = np.count_nonzero(patterns[:, None] != patterns[None, :], axis=2)
    np.fill_diagonal(distances, channels + 1)
    nearest = distances == distances.min(axis=1, keepdims=True)
    linked = nearest & nearest.T
    remaining = set(range(len(patterns)))
    components = []
    while remaining:
        todo = [min(remaining)]
        remaining.remove(todo[0])
        members = []
        while todo:
            node = todo.pop()
            members.append(node)
            neighbours = sorted(remaining.intersection(np.flatnonzero(linked[node])))
            remaining.difference_update(neighbours)
            todo.extend(neighbours)
        components.append(sorted(members))
    centers = np.stack([patterns[indices].mean(axis=0) for indices in components])
    return centers, components, patterns


def signed_centers(centers, count, seed):
    pairs = np.array(list(permutations(range(len(centers)), 2)))
    if not len(pairs):
        raise ValueError('The calibration set contains only one sensory group')
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    plus, minus = centers[pairs[np.resize(order, count)]].transpose(1, 0, 2)
    delta = plus - minus
    weight = 4 * delta / (delta * delta).sum(axis=1, keepdims=True)
    bias = -((plus + minus) * weight).sum(axis=1) / 2
    return weight, bias


def prototype_model(family, seed, device, calibration=None):
    model = population_model(FAMILIES[family], seed, device, calibration)
    if calibration is not None:
        raw = model.alphabet.detach().cpu()[calibration.cpu()].numpy()
        centers, _, _ = event_centers(raw)
        gate = model.cells[0].gate
        weights, bias = signed_centers(centers, gate.out_features, seed)
        with torch.no_grad():
            gate.weight.zero_()
            gate.weight[:, -weights.shape[1]:].copy_(torch.as_tensor(weights))
            gate.bias.copy_(torch.as_tensor(bias))
    return model
