"""Replay independently trained SNNs on crossed old rules, new rules, and decisive votes."""
import argparse
import hashlib
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch

from .candidate_cases import make_cases, sensor_cases
from .candidate_models import candidate_model
from .evaluate import load_fit, predict, table
from .evidence_data import correct_responses


AGES = (0, 4, 16)
FAMILIES = ('dmp30', 'event_only', 'static_event', 'prototype_recent', 'prototype_hold', 'gru64')
SEEDS = (42, 43, 44)
N = 120
GAP = 2
DESIGN = dict(task='evidence', n_histories=N, rule_ages=list(AGES), gaps=[0, GAP], test_seed=120201)


def cases():
    source = sensor_cases(make_cases(DESIGN), N, 120202)
    # Thirty ways to put two A and two B around a single decisive observation.
    designs = [(k, ones) for k in range(5) for ones in combinations([i for i in range(5) if i != k], 2)]
    assignment = np.random.default_rng(120203).permutation(np.tile(np.arange(30), N // 30))
    base = np.zeros((N, 2, 5), dtype=int)
    for h, index in enumerate(assignment):
        decisive, ones = designs[index]
        base[h, :, list(ones)] = 1
        base[h, 1, decisive] = 1
    assert (base.sum(2) == [2, 3]).all() and ((base[:, 1] != base[:, 0]).sum(1) == 1).all()
    results = {}
    for age in AGES:
        tokens, last = source[age, GAP]
        tokens = tokens.reshape(N, 2, 2, 2, -1)
        stop = last.reshape(N, 8)[:, 0]
        steps = stop[:, None] - GAP - np.arange(5, 0, -1)
        variants = np.broadcast_to(tokens[:, None], (N, 2, *tokens.shape[1:])).copy()
        h = np.arange(N)[:, None]
        for old, new, majority, query in product(range(2), repeat=4):
            seq = variants[:, old, new, majority, query]
            seq[:, 0] = 5 * old + seq[:, 0] % 5
            seq[h, steps] = 5 * (2 + base[:, majority]) + seq[h, steps] % 5
            for k in range(N):
                roles = seq[k, :stop[k]+1] // 5
                assert np.array_equal(roles[roles < 2], [old, new])
                assert correct_responses(roles)[-1] == (new == majority == query)
        results[age] = variants.reshape(N * 16, -1), np.repeat(stop, 16)
    return results


def metrics(pred):
    # Array axes are history, old rule, new rule, local majority and query.
    old, new, local, query = np.indices((2, 2, 2, 2))
    right = pred == ((new == local) & (local == query))
    new_rule = [right[:, :, :, q, q].all(axis=2) for q in (0, 1)]
    vote = [right[:, :, q, :, q].all(axis=2) for q in (0, 1)]
    return dict(repeat8=right[:, old==new].all(axis=1).mean(),
                switch8=right[:, old!=new].all(axis=1).mean(),
                latest_rule_pair=np.mean(new_rule), decisive_vote_pair=np.mean(vote),
                obsolete_rule_changes_choice=(pred[:, 0] != pred[:, 1]).mean(),
                all16=right.reshape(N,16).all(axis=1).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    batches = cases()
    rows, decisions = [], {}
    reference = None
    for family in FAMILIES:
        model, done, history = load_fit(args.study, family, args.seed, candidate_model)
        signature = (done['train_hash'], [item['order_hash'] for item in history])
        if reference is None:
            reference = signature
        assert signature == reference and done['epochs'] == 80
        digest = hashlib.sha256((args.study/'runs'/str(args.seed)/family/'best.pt').read_bytes()).hexdigest()
        for age,(x,end) in batches.items():
            logits, _ = predict(model,(x,end))
            assert np.isfinite(logits).all()
            actions = logits.argmax(1).reshape(N,2,2,2,2)
            decisions[f'{family}_age{age}'] = actions.astype(np.uint8)
            rows.append(dict(family=family,seed=args.seed,age=age,histories=N,
                             params=done['parameters'],checkpoint=digest,**metrics(actions)))
        print(args.seed,family,flush=True)
    table(args.output/f'seed-{args.seed}.csv',rows)
    np.savez_compressed(args.output/f'answers-{args.seed}.npz',**decisions)


if __name__ == '__main__':
    main()
