"""Paired behavioral tests and out-of-sample decoders with frozen native weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import CONDITIONS, HOLD, factorial, score_choices
from .models import create


def table(destination, rows):
    with destination.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_fit(root, family, seed, model_factory=create):
    folder = root/'runs'/str(seed)/family
    done = json.loads((folder/'done.json').read_text())
    history = json.loads((folder/'history.json').read_text())
    point = torch.load(folder/'best.pt', map_location='cpu')
    assert done['family'] == family and done['seed'] == seed
    assert all(done[k] == v for k,v in point['identity'].items())
    assert done['protocol'] == hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
    assert [item['epoch'] for item in history] == list(range(1,done['epochs']+1))
    assert min(history,key=lambda v:v['validation'])['epoch'] == done['best_epoch'] == point['epoch']
    model = model_factory(family, seed, 'cpu')
    model.load_state_dict(point['model'], strict=True)
    return model.eval(), done, history


@torch.no_grad()
def predict(model, cases, get_states=False):
    tokens, last = cases
    logits, candidates, stables = [], [], []
    for a, positions in zip(torch.from_numpy(tokens).split(64), torch.from_numpy(last).split(64)):
        index = torch.arange(len(a))
        output = model(a)
        logits.append(output[index,positions].numpy())
        if get_states:
            # Decode from a separate pass whose input actually ends before the
            # final query. This also excludes round-off from a future FFT input.
            prefix = a.masked_fill(torch.arange(a.shape[1])[None] >= positions[:,None], len(model.alphabet)-1)
            model(prefix)
            cell = model.cells[-1]
            t = HOLD * positions - 1  # Final frame of the local cue, before the query.
            candidates.append(cell.last_state[index,t].numpy())
            stables.append(cell.last_stable[index,t].numpy())
    scores = np.concatenate(logits)
    if not get_states:
        return scores, None
    # X and Y follow identical prefixes. Keep one copy of each of the four prefixes.
    selected = np.tile(CONDITIONS[:,2]==0,len(scores)//8)
    return scores, {'candidate':np.concatenate(candidates)[selected], 'stable':np.concatenate(stables)[selected]}


def linear_decoders(calibration, test):
    design = CONDITIONS[CONDITIONS[:,2]==0,:2]
    rows = []
    for state in calibration:
        x, v = calibration[state].astype(np.float64), test[state].astype(np.float64)
        y = np.tile(design, (len(x)//len(design),1))*2-1
        ytest = np.tile(design, (len(v)//len(design),1))
        center, scale = x.mean(0), x.std(0).clip(min=1e-7)
        x, v = (x-center)/scale, (v-center)/scale
        regularizer = np.eye(x.shape[1])*.01
        weights = np.linalg.solve(x.T@x/len(x)+regularizer, x.T@(y-y.mean(0))/len(x))
        accuracy = ((v@weights+y.mean(0)>0)==ytest).mean(0)
        for key, value in zip(('rule','cue'),accuracy):
            rows.append(dict(state=state, label=key, accuracy=float(value)))
    return rows


def evaluate(root):
    settings = json.loads((root/'protocol.json').read_text())
    arms, seeds = settings['families'], settings['seeds']
    cases = {lag:factorial(settings['test_histories'],settings['test_seed'],lag)
             for lag in settings['intervening_pairs']}
    longest = max(cases)
    calibration = factorial(settings['decoder_histories'],settings['decoder_seed'],longest)
    rows, probes, inventory, orders, output = [], [], [], {}, {}
    for seed in seeds:
        for family in arms:
            model, info, history = load_fit(root,family,seed)
            assert info['epochs']==settings['epochs']
            order = [r['order_hash'] for r in history]
            assert orders.setdefault(seed,order) == order
            folder = root/'runs'/str(seed)/family
            inventory.append(dict(family=family,seed=seed,epochs=info['epochs'],best_epoch=info['best_epoch'],
                parameters=info['parameters'],train_hash=info['train_hash'],
                checkpoint_sha256=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()))
            for lag, batch in cases.items():
                analyze = family=='dual_gain30' and lag==longest
                scores, state = predict(model,batch,analyze)
                assert scores.shape == (settings['test_histories']*8,2) and np.isfinite(scores).all()
                output[f'{family}-{seed}-{lag}'] = scores
                metrics = score_choices(scores.argmax(1))
                rows.append(dict(family=family,seed=seed,intervening_pairs=lag,
                                 **{k:float(v.mean()) for k,v in metrics.items()}))
                if analyze:
                    _, calibration_states = predict(model,calibration,True)
                    probes.extend(dict(seed=seed,**r) for r in linear_decoders(calibration_states,state))
            print(seed,family,rows[-1]['all_eight'],flush=True)
    assert len(set(row['train_hash'] for row in inventory)) == 1
    np.savez_compressed(root/'final-logits.npz', **output)
    table(root/'scores.csv',rows)
    table(root/'state-decoders.csv',probes)
    table(root/'training.csv',inventory)
    means = []
    for family in arms:
        for lag in cases:
            group = [r for r in rows if r['family']==family and r['intervening_pairs']==lag]
            means.append(dict(family=family,intervening_pairs=lag,
                        **{key:np.mean([r[key] for r in group]) for key in ('all_eight','balanced','rule_pair','cue_pair')}))
    table(root/'means.csv',means)
    # The same background appears under all eight changes and all three fits.
    # Resample backgrounds as clusters and keep the training seeds paired and fixed.
    rng = np.random.default_rng(281245)
    ix = rng.integers(settings['test_histories'],size=(4000, settings['test_histories']))
    contrasts = []
    def exact(f,s):
        scores = output[f'{f}-{s}-{longest}']
        return score_choices(scores.argmax(1))['all_eight'].astype(float)
    for baseline in ('dmp30','two_step_gain30'):
        paired = np.stack([exact('dual_gain30',s)-exact(baseline,s) for s in seeds])
        ci = np.quantile(paired.mean(0)[ix].mean(1),[.025,.975])
        contrasts.append(dict(reference=baseline,improvement_points=100*paired.mean(),
                         seed_points=(100*paired.mean(1)).tolist(),
                         paired_background_interval_points=(100*ci).tolist()))
    (root/'contrasts.json').write_text(json.dumps(contrasts,indent=2)+'\n')


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('root',type=Path)
    parsed = args.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    evaluate(parsed.root)
