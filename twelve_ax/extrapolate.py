"""One fixed longer delay, paired with an in-range control on the same backgrounds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from .data import block, CONDITIONS, score_choices
from .evaluate import load_fit, predict, table


def case_pair(p):
    rng = np.random.default_rng(p['seed'])
    n = p['histories']
    cases = {}
    for lag in p['intervening_pairs']:
        width = 19 + 1 + 2*lag + 2
        cases[lag]=(np.full((n*8,width),6,dtype=np.int64),np.empty(n*8,dtype=np.int64))
    for i in range(n):
        first = block(rng)
        intervening = block(rng, max(cases), rule=0)[1:]
        for lag,(tokens,last) in cases.items():
            for j,(rule,cue,query) in enumerate(CONDITIONS):
                stream = [*first,rule,*intervening[:2*lag],2+cue,4+query]
                k = 8*i+j
                tokens[k,:len(stream)] = stream
                last[k] = len(stream)-1
    return cases


def evaluate(root):
    p = json.loads((root/'long-delay.json').read_text())
    protocol = json.loads((root/'protocol.json').read_text())
    cases = case_pair(p)
    rows, stored = [], {}
    for seed in protocol['seeds']:
        for family in protocol['families']:
            model,_,_ = load_fit(root, family, seed)
            for lag,batch in cases.items():
                logits,_ = predict(model,batch)
                assert logits.shape==(8*p['histories'],2) and np.isfinite(logits).all()
                stored[f'{family}-{seed}-{lag}']=logits
                metric = score_choices(logits.argmax(1))
                rows.append(dict(family=family,seed=seed,intervening_pairs=lag,
                            **{k:float(v.mean()) for k,v in metric.items()}))
            print(seed,family,rows[-1]['all_eight'],flush=True)
    np.savez_compressed(root/'long-delay-logits.npz',**stored)
    table(root/'long-delay-scores.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    evaluate(args.root)
