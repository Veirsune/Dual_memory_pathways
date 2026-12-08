"""Compare frozen models on newly reserved independent trajectories."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .data import trajectories,make_mask,encode
from .evaluate import kalman,metrics,predict
from .models import create
from .predictive import create_predictive


def run(initial,feedback,device='cpu'):
    initial=Path(initial);feedback=Path(feedback);out=feedback/'confirmation';out.mkdir(exist_ok=True)
    norm=json.loads((initial/'data/normalization.json').read_text())
    mean=np.array(norm['mean'],dtype='float32');scale=np.array(norm['scale'],dtype='float32')
    spec=json.loads((feedback/'protocol.json').read_text())['confirmation']
    truth,obs,masses=trajectories(spec['trajectories'],spec['trajectory_seed'])
    cases={}
    for length in spec['gaps']:
        valid,starts,lengths=make_mask(len(truth),128,0,length)
        cases[f'gap{length}']=dict(x=encode(obs,valid,norm['obs_scale']),truth=truth,
            observations=obs,valid=valid,starts=starts,lengths=lengths,masses=masses)
    z,y,m=trajectories(spec['trajectories'],spec['switch_seed'],mode='switch')
    v,s,l=make_mask(len(z),128,0,32)
    cases['switch']=dict(x=encode(y,v,norm['obs_scale']),truth=z,observations=y,valid=v,starts=s,lengths=l,masses=m)
    for name,c in cases.items():np.savez_compressed(out/(name+'-data.npz'),**c)
    rows={}
    families=['dmp30','single30','dual30','single60','gru64','rkn30','feedback_stable','feedback_candidate']
    for family in families+['kalman_nominal','kalman_oracle']:
        model=None
        if not family.startswith('kalman'):
            is_feedback=family.startswith('feedback')
            source=feedback if is_feedback else initial
            folder=source/'runs/42'/family
            done=json.loads((folder/'done.json').read_text());assert done['epochs']==80
            checkpoint=torch.load(folder/'best.pt',map_location=device)
            assert checkpoint['epoch']==done['best_epoch'] and checkpoint['identity']==json.loads((folder/'identity.json').read_text())
            model=create_predictive(device=device,feedback_source=family.split('_')[1]) if is_feedback else create(family,device=device)
            model.load_state_dict(checkpoint['model'])
        rows[family]={}
        for name,c in cases.items():
            pred=kalman(c,oracle=family=='kalman_oracle') if model is None else predict(model,c['x'],device)*scale+mean
            rows[family][name]=metrics(pred,c,scale.astype('float64'))
            np.savez_compressed(out/(family+'-'+name+'.npz'),predictions=pred.astype('float32'))
        (out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(family,rows[family]['gap32']['missing'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial',required=True);p.add_argument('--feedback',required=True);p.add_argument('--device',default='cpu')
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a.initial,a.feedback,a.device)
