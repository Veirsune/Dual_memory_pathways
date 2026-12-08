"""Use the selected DMP recipe and paired RNGs; resume after any completed epoch."""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .frame_data import frames
from .snn import seed_all, reset
from .augment import CleanAugment
from .strong import HERE, SEED, ARMS, StrongGated
from .accuracy_model import AccuracyModel

def atomic(path, value, binary=False):
    tmp = path.with_name('.'+path.name+'.tmp')
    if binary:
        torch.save(value,tmp)
    else:
        tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)

def fit(family, raw, output):
    dest = output/family
    dest.mkdir(exist_ok=True, parents=True)
    data, labels = frames(raw)
    x = torch.from_numpy(data)
    assert x.shape == (8156,100,140) and len(labels)==8156
    base = AccuracyModel('dmp30','mean')
    base.load_state_dict(torch.load(HERE/'cold-dmp30.pt', map_location='cpu'))
    model = base if family == 'dmp30' else StrongGated(family, base)
    protocol = json.loads((HERE/'protocol.json').read_text())
    identity = dict(family=family, protocol_sha256=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),
                    train_parameters=sum(p.numel() for p in model.parameters()))
    assert protocol['seed']==SEED and protocol['epochs']==200
    seed_all(SEED)
    rng = torch.Generator().manual_seed(SEED+2026)
    aug = CleanAugment(SEED+2026,warp=False)
    ds = TensorDataset(x,torch.from_numpy(labels),torch.arange(len(x)))
    loader = DataLoader(ds,batch_size=128,shuffle=True,generator=rng)
    opt = torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,200,eta_min=.00005)
    history = []
    cp = dest/'last.pt'
    if cp.is_file():
        saved = torch.load(cp, map_location='cpu')
        assert saved['identity']==identity
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        sched.load_state_dict(saved['scheduler'])
        rng.set_state(saved['order_rng'])
        aug.generator.set_state(saved['aug_rng'])
        torch.set_rng_state(saved['drop_rng'])
        history = saved['history']
    for epoch in range(len(history)+1,201):
        t = time.monotonic()
        model.train()
        hits = 0
        loss_sum = 0.
        shuff = hashlib.sha256()
        for bx, by, indices in loader:
            shuff.update(indices.numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            z = model(aug(bx))
            loss = torch.nn.functional.cross_entropy(z,by)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            reset(model)
            hits += int((z.argmax(1)==by).sum())
            loss_sum += loss.item()*len(by)
        sched.step()
        # These signatures verify shuffle, augmentation and dropout streams across arms.
        history.append(dict(epoch=epoch,correct=hits,loss=loss_sum/len(x), lr=sched.get_last_lr()[0],
                            order_hash=shuff.hexdigest(),aug_hash=hashlib.sha256(aug.generator.get_state().numpy().tobytes()).hexdigest(),
                            drop_hash=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),seconds=time.monotonic()-t))
        atomic(cp,dict(identity=identity,history=history,model=model.state_dict(),optimizer=opt.state_dict(),
                       scheduler=sched.state_dict(),order_rng=rng.get_state(),aug_rng=aug.generator.get_state(),
                       drop_rng=torch.get_rng_state()),True)
        atomic(dest/'progress.json',history[-1])
        print(family,epoch,hits,round(history[-1]['seconds'],1),flush=True)
    atomic(dest/'final.pt',model.state_dict(),True)
    atomic(dest/'history.json',history)
    atomic(dest/'done.json',dict(**identity,epochs=len(history)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('family',choices=('dmp30', *ARMS))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from pathlib import Path
    p.add_argument('--raw', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    fit(args.family, args.raw, args.output)
