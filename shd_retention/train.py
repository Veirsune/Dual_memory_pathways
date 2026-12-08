"""SHD matched fine-tuning using only word labels, all arms tested on held-out L80."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from unified_clean.model import make_model
from unified_clean.train import atomic, digest, read_data
from vision_tasks.cpu_lif import enable_cpu_scan

root=Path(__file__).resolve().parent
spec=json.loads((root/'mixed-design.json').read_text())
extra=json.loads((root/'mixed-additional.json').read_text())
assert extra['primary_design_sha256']==digest(root/'mixed-design.json')
families=spec['families']+extra['families']
tails=[('clean',0)]*4+[('silence',20),('silence',40),('noise',20),('noise',40)]

def evaluate_all(model, x, y):
    model.eval()
    rng=np.random.default_rng(980101)
    predictions={k:[] for k in ['clean_whole','clean_last20','silence80','noise80']}
    # The FFT kernels cached here are reused in subsequent training.
    with torch.no_grad():
        for i in range(0,len(y),16):
            data=x[i:i+16].float()
            shape=(len(data),80,140)
            noise=torch.from_numpy(rng.poisson(.125,size=shape).astype('float32'))
            clean=model(data)
            outputs={'clean_whole':clean,'clean_last20':clean[:,-20:],
                     'silence80':model(torch.cat((data,torch.zeros_like(noise)),1))[:,-20:],
                     'noise80':model(torch.cat((data,noise),1))[:,-20:]}
            for k,z in outputs.items():
                assert z.isfinite().all()
                predictions[k].append(z.mean(1).argmax(1).numpy())
    return {k:np.concatenate(v) for k,v in predictions.items()}

def run(fam, clean_runs, data_dir, output):
    assert fam in families
    source=clean_runs/'shd'/'42'/fam
    result=json.loads((source/'result.json').read_text())
    dest=output/'mixed'/fam
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'results.json').is_file():return
    identity={'family':fam,'seed':42,'clean_sha256':digest(source/'best.pt'),'mixed_design_sha256':digest(root/'mixed-design.json')}
    assert result['best_sha256']==identity['clean_sha256']
    data,h=read_data('shd',data_dir,'cpu')
    assert h==result['data_sha256']
    train,y=data['train']
    tx,ty=data['test']
    model=make_model('shd',fam,42)
    enable_cpu_scan(model)
    model.load_state_dict(torch.load(source/'best.pt',map_location='cpu'))
    prefile=dest/'pre.npz'
    if not prefile.exists():
        pre=evaluate_all(model,tx,ty)
        with np.load(source/'predictions.npz') as p:
            assert np.array_equal(pre['clean_whole'],p['clean'])
            assert np.array_equal(ty.numpy(),p['labels'])
        np.savez_compressed(dest/'pre.tmp.npz',labels=ty.numpy(),**pre)
        (dest/'pre.tmp.npz').replace(prefile)
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    history=[]
    last=dest/'last.pt'
    if last.is_file():
        saved=torch.load(last,map_location='cpu')
        assert saved['identity']==identity
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        history=saved['history']
    for epoch in range(len(history)+1,spec['epochs']+1):
        model.train()
        rng=np.random.default_rng(612000+epoch)
        noise_rng=np.random.default_rng(613000+epoch)
        order=rng.permutation(len(y))
        example_count={f'{kind}{length}':0 for kind,length in tails}
        loss_sum=0.
        trace=hashlib.sha256(order.tobytes())
        for begin in range(0,len(y),128):
            ids=order[begin:begin+128]
            conditions=rng.permutation(len(tails))
            opt.zero_grad(set_to_none=True)
            for j,offset in enumerate(range(0,len(ids),16)):
                batch=ids[offset:offset+16]
                x=train[batch].float(); labels=y[batch]
                kind,length=tails[conditions[j]]
                example_count[f'{kind}{length}']+=len(batch)
                trace.update(bytes([int(conditions[j]),len(batch)]))
                if length:
                    shape=(len(labels),length,140)
                    if kind=='noise':
                        n=noise_rng.poisson(.125,size=shape).astype('uint8')
                        trace.update(n.tobytes())
                        added=torch.from_numpy(n).float()
                    else:
                        added=x.new_zeros(shape)
                    x=torch.cat((x,added),dim=1)
                z=model(x)
                loss=.5*(F.cross_entropy(z.mean(1),labels,reduction='sum')+F.cross_entropy(z[:,-20:].mean(1),labels,reduction='sum'))
                (loss/len(ids)).backward()
                loss_sum+=loss.detach().item()
            opt.step()
        assert np.isfinite(loss_sum) and sum(example_count.values())==len(y)
        row=dict(epoch=epoch,loss=loss_sum/len(y),examples=example_count,inputs_sha256=trace.hexdigest())
        history.append(row)
        atomic(last,dict(identity=identity,model=model.state_dict(),optimizer=opt.state_dict(),history=history),True)
        atomic(dest/'progress.json',row)
        print(fam,epoch,round(row['loss'],4),flush=True)
    atomic(dest/'final.pt',model.state_dict(),True)
    post=evaluate_all(model,tx,ty)
    np.savez_compressed(dest/'post.tmp.npz',labels=ty.numpy(),**post)
    (dest/'post.tmp.npz').replace(dest/'post.npz')
    atomic(dest/'history.json',history)
    metrics={}
    for phase in ['pre','post']:
        with np.load(dest/(phase+'.npz')) as pred:
            assert np.array_equal(pred['labels'],ty.numpy())
            metrics[phase]={k:int((pred[k]==pred['labels']).sum()) for k in pred.files if k!='labels'}
    atomic(dest/'results.json',dict(**identity,epochs=len(history),official_test=len(ty),metrics=metrics,
         final_sha256=digest(dest/'final.pt'),pre_sha256=digest(prefile),post_sha256=digest(dest/'post.npz')))
    print(fam,metrics,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family',choices=families)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','3')))
    parser.add_argument('--clean-runs', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.family, args.clean_runs, args.data, args.output)
