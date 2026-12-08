"""Fixed-epoch training with selection on a disjoint validation split only."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .models import TRAIN_ARMS,create,resources


def write_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


@torch.no_grad()
def validation(model,x,y,batch):
    model.eval();total=0.
    for i in range(0,len(x),batch):
        pred=model(x[i:i+batch]);total+=float((pred-y[i:i+batch]).square().sum())
    return total/y.numel()


def train(args):
    root=Path(args.root);dest=root/'runs'/str(args.seed)/args.family;dest.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text())
    epochs=protocol['epochs'];batch=protocol['batch']
    calibration=torch.from_numpy(np.load(root/'data/train.npz')['x'][:128])
    model=create(args.family,args.seed,args.device,calibration)
    data=[]
    for split in ('train','validation'):
        a=np.load(root/'data'/(split+'.npz'))
        data.append(tuple(torch.from_numpy(a[k].astype('float32')).to(args.device) for k in ('x','target')))
    (x,y),(vx,vy)=data
    optimizer=torch.optim.AdamW(model.parameters(),lr=protocol['learning_rate'],weight_decay=protocol['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=protocol['learning_rate']/20)
    generator=torch.Generator().manual_seed(args.seed+20261127)
    history=[];best=float('inf');best_epoch=0
    identity=dict(family=args.family,seed=args.seed,device=args.device,**resources(model,args.family),
        protocol_sha256=hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest(),
        train_sha256=hashlib.sha256((root/'data/train.npz').read_bytes()).hexdigest())
    write_json(dest/'identity.json',identity)
    if (dest/'last.pt').exists():
        saved=torch.load(dest/'last.pt',map_location=args.device)
        assert saved['identity']==identity
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);generator.set_state(saved['rng'].cpu())
        history=saved['history'];best=saved['best'];best_epoch=saved['best_epoch']
    start=time.monotonic()
    for epoch in range(len(history)+1,epochs+1):
        model.train();total=0.;t=time.monotonic()
        order=torch.randperm(len(x),generator=generator)
        for indices in order.split(batch):
            indices=indices.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss=(model(x[indices])-y[indices]).square().mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=loss.item()*len(indices)
        v=validation(model,vx,vy,batch)
        scheduler.step()
        if v<best:
            best=v;best_epoch=epoch
            torch.save({'identity':identity,'model':model.state_dict(),'epoch':epoch,'validation_mse':best},dest/'best.pt')
        row=dict(epoch=epoch,train_mse=total/len(x),validation_mse=v,
                 seconds=time.monotonic()-t,order_hash=hashlib.sha256(order.numpy().tobytes()).hexdigest())
        history.append(row);write_json(dest/'history.json',history);write_json(dest/'progress.json',row)
        if epoch%5==0 or epoch==epochs:
            tmp=dest/'checkpoint.tmp'
            torch.save(dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),rng=generator.get_state(),history=history,best=best,best_epoch=best_epoch),tmp)
            tmp.replace(dest/'last.pt')
        print(json.dumps(dict(family=args.family,seed=args.seed,**row)),flush=True)
    write_json(dest/'done.json',dict(**identity,epochs=epochs,best_epoch=best_epoch,
        best_validation_mse=best,training_seconds=sum(h['seconds'] for h in history),
        invocation_seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--family',choices=TRAIN_ARMS,required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);train(a)
