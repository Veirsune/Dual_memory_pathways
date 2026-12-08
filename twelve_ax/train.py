"""Fit one protocol-defined classifier with validation-only checkpoint selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from continuous_observation.train import write_json
from .data import training_set
from .models import create


def weighted_loss(logits, labels, weights):
    return F.cross_entropy(logits.reshape(-1, 2), labels.flatten(),
                           weight=weights, ignore_index=-100, reduction='sum')


def make_splits(p, device):
    result = []
    for name in ('train','validation'):
        x, y = training_set(p[name], p[name+'_seed'])
        result.append((torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)))
    return result


@torch.no_grad()
def validation(model, x, y, weights, batch):
    model.eval()
    numerator = sum(float(weighted_loss(model(a), b, weights))
                    for a, b in zip(x.split(batch), y.split(batch)))
    return numerator / float(weights[y[y>=0]].sum())


def fit(root, family, seed, device, splits=None, model_factory=create, class_weights=None):
    p = json.loads((root/'protocol.json').read_text())
    assert family in p['families'] and seed in p['seeds']
    (x, y), (vx, vy) = splits if splits is not None else make_splits(p, device)
    dest = root/'runs'/str(seed)/family
    dest.mkdir(parents=True, exist_ok=True)
    model = model_factory(family, seed, device, x[:128].cpu())
    identity = dict(family=family, seed=seed, parameters=sum(t.numel() for t in model.parameters()),
                    protocol=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest(),
                    train_hash=hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest())
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, p['epochs'], eta_min=p['lr']/20)
    weights = torch.as_tensor([2/3, 2.] if class_weights is None else class_weights,
                              dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(seed+20261128)
    best, history = float('inf'), []
    if (dest/'last.pt').exists():
        state = torch.load(dest/'last.pt', map_location=device)
        assert state['identity'] == identity
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        generator.set_state(state['rng'].cpu())
        history, best = state['history'], state['best']
    for epoch in range(len(history)+1, p['epochs']+1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        for selection in order.split(p['batch']):
            sel = selection.to(device)
            bx, by = x[sel], y[sel]
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_loss(model(bx), by, weights)/weights[by[by>=0]].sum()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        valid = validation(model, vx, vy, weights, p['batch'])
        if not np.isfinite(valid):
            raise ValueError('Nonfinite validation loss')
        scheduler.step()
        if valid < best:
            best = valid
            tmp = dest/'best.tmp'
            torch.save(dict(identity=identity, epoch=epoch, loss=valid, model=model.state_dict()), tmp)
            tmp.replace(dest/'best.pt')
        row = dict(epoch=epoch, validation=valid,
                   order_hash=hashlib.sha256(order.numpy().tobytes()).hexdigest())
        history.append(row)
        write_json(dest/'progress.json', row)
        if epoch%5 == 0 or epoch == p['epochs']:
            tmp = dest/'last.tmp'
            torch.save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), rng=generator.get_state(), history=history, best=best), tmp)
            tmp.replace(dest/'last.pt')
    write_json(dest/'history.json', history)
    write_json(dest/'done.json', dict(**identity, epochs=len(history),
               best_epoch=min(history, key=lambda row:row['validation'])['epoch'], loss=best))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--family', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.root, args.family, args.seed, args.device)
