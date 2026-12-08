"""One common evaluation, paired trajectories and classical filtering references."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import dynamics,evaluation_cases
from .models import create,ARMS


def kalman(case,oracle=False):
    n,t=case['truth'].shape[:2]
    mean=np.zeros((n,4));cov=np.broadcast_to(np.diag([.25,.25,.0025,.0025]),(n,4,4)).copy()
    q=np.eye(4)*.0001;r=np.eye(2)*.01;eye=np.eye(4);h=np.eye(4)[:2]
    estimates=[]
    for k in range(t):
        a=dynamics(case['masses'][:,k] if oracle else np.full(n,100.))
        mean=np.einsum('bij,bj->bi',a,mean);cov=a@cov@a.transpose(0,2,1)+q
        gain=cov[:,:,:2]@np.linalg.inv(cov[:,:2,:2]+r)
        gain*=case['valid'][:,k,None,None]
        mean+=np.einsum('bij,bj->bi',gain,case['observations'][:,k]-mean[:,:2])
        c=eye-gain@h
        cov=c@cov@c.transpose(0,2,1)+gain@r@gain.transpose(0,2,1)
        estimates.append(mean.copy())
    return np.stack(estimates,1)


def metrics(pred,case,scale):
    squared=(pred-case['truth'])**2
    n,t=squared.shape[:2];clock=np.arange(t)[None]
    start=case['starts'][:,None];end=start+case['lengths'][:,None]
    masks={'all':np.ones((n,t),bool),'observed':case['valid'],'missing':~case['valid'],
           'recovery8':(clock>=end)&(clock<end+8)&(case['lengths'][:,None]>0),
           'steps80to87':np.broadcast_to((clock>=80)&(clock<88),(n,t)),
           'steps88to95':np.broadcast_to((clock>=88)&(clock<96),(n,t)),
           'steps96to127':np.broadcast_to(clock>=96,(n,t))}
    result={}
    for name,mask in masks.items():
        if mask.any():
            s=squared[mask]
            result[name]=dict(position_rmse=float(np.sqrt(s[:,:2].mean())),
                              velocity_rmse=float(np.sqrt(s[:,2:].mean())),
                              standardized_mse=float((s/scale**2).mean()))
    return result


@torch.no_grad()
def predict(model,x,device,batch=128):
    model.eval();parts=[]
    for i in range(0,len(x),batch):
        parts.append(model(torch.as_tensor(x[i:i+batch],device=device,dtype=torch.float32)).cpu().numpy())
    return np.concatenate(parts)


def evaluate(args):
    root=Path(args.root);out=root/'evaluation'/str(args.seed);out.mkdir(parents=True,exist_ok=True)
    norm=json.loads((root/'data/normalization.json').read_text())
    mean=np.array(norm['mean']);scale=np.array(norm['scale'])
    cases=dict(evaluation_cases(root/'data'))
    summary=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
    families=args.families.split(',') if args.families else list(ARMS)
    for family in families+['kalman_nominal','kalman_oracle']:
        model=None
        if not family.startswith('kalman'):
            model=create(family,args.seed,args.device)
            saved=torch.load(root/'runs'/str(args.seed)/family/'best.pt',map_location=args.device)
            model.load_state_dict(saved['model'])
        summary[family]={}
        for name,case in cases.items():
            pred=kalman(case,family=='kalman_oracle') if model is None else predict(model,case['x'],args.device)*scale+mean
            summary[family][name]=metrics(pred,case,scale)
            np.savez_compressed(out/(family+'-'+name+'.npz'),predictions=pred.astype('float32'),
                                truth=case['truth'],valid=case['valid'],starts=case['starts'],lengths=case['lengths'])
        print(family,json.dumps(summary[family]['gap32']),flush=True)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if 'dual30' in families:
        model=create('dual30',args.seed,args.device)
        model.load_state_dict(torch.load(root/'runs'/str(args.seed)/'dual30/best.pt',map_location=args.device)['model'])
        diagnostics={}
        for kind,step in [('clear',40),('freeze',72)]:
            for cell in model.cells:cell.intervention=(kind,step)
            pred=predict(model,cases['gap32']['x'],args.device)*scale+mean
            diagnostics[kind]=metrics(pred,cases['gap32'],scale)
            np.savez_compressed(out/('dual30-intervention-'+kind+'.npz'),predictions=pred.astype('float32'))
        (out/'interventions.json').write_text(json.dumps(diagnostics,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--families');p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);evaluate(a)
