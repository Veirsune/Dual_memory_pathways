"""Independent-trajectory effects, a known-model parameter filter, and figures."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .evaluate import metrics
from .parameter_filter import parameter_filter

LABELS={'dmp30':'DMP 30','single30':'Gated 30','dual30':'Candidate + stable',
        'single60':'Gated 60','gru64':'GRU 64','rkn30':'RKN',
        'feedback_stable':'Stable feedback','feedback_candidate':'Candidate feedback',
        'kalman_nominal':'Nominal KF','kalman_oracle':'Oracle KF','parameter_ekf':'State + parameter EKF'}


def run(initial,feedback):
    initial=Path(initial);feedback=Path(feedback);root=feedback/'confirmation'
    summary=json.loads((root/'summary.json').read_text())
    norm=json.loads((initial/'data/normalization.json').read_text());scale=np.array(norm['scale'])
    cases={name:dict(np.load(root/(name+'-data.npz'))) for name in ['gap0','gap8','gap16','gap32','gap64','switch']}
    summary['parameter_ekf']={};parameter_details={}
    for name,case in cases.items():
        pred,result=parameter_filter(case,return_details=True)
        # The reference implementation's details are deliberately separate from neural training.
        summary['parameter_ekf'][name]=metrics(pred,case,scale)
        np.savez_compressed(root/('parameter_ekf-'+name+'.npz'),predictions=pred.astype('float32'),kappa=result['kappa'])
        parameter_details[name]={k:v for k,v in result.items() if not isinstance(v,np.ndarray)}
    (root/'summary-with-parameter-filter.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'parameter-filter-details.json').write_text(json.dumps(parameter_details,indent=2)+'\n')
    def errors(f,case):
        p=np.load(root/(f+'-'+case+'.npz'))['predictions']
        return (((p-cases[case]['truth'])/scale)**2).mean(-1)
    rows=[]
    for family in LABELS:
        s=summary[family];info={}
        if not family.startswith('kalman') and family!='parameter_ekf':
            runroot=feedback if family.startswith('feedback') else initial
            info=json.loads((runroot/'runs/42'/family/'done.json').read_text())
        rows.append(dict(family=family,model=LABELS[family],parameters=info.get('parameters'),
            persistent_state=info.get('persistent_state'),clean=s['gap0']['all']['standardized_mse'],
            missing_mean=float(np.mean([s['gap'+str(l)]['missing']['standardized_mse'] for l in [8,16,32]])),
            recovery_mean=float(np.mean([s['gap'+str(l)]['recovery8']['standardized_mse'] for l in [8,16,32]])),
            missing32=s['gap32']['missing']['standardized_mse'],unseen64=s['gap64']['missing']['standardized_mse'],
            change_first8=s['switch']['steps80to87']['standardized_mse']))
    with (root/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    index={r['family']:r for r in rows};rng=np.random.default_rng(271231);effects={}
    stable=np.mean([errors('feedback_stable','gap'+str(l))[:,40:40+l].mean(1) for l in [8,16,32]],axis=0)
    for reference in ['feedback_candidate','single60','dual30','gru64','rkn30']:
        ref=np.mean([errors(reference,'gap'+str(l))[:,40:40+l].mean(1) for l in [8,16,32]],axis=0)
        delta=stable-ref
        bs=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
        effects[reference]=dict(stable_minus_reference=float(delta.mean()),
            relative_reduction=float((ref.mean()-stable.mean())/ref.mean()),
            trajectory_ci95=np.quantile(bs,[.025,.975]).tolist())
    trigger=all(effects[f]['relative_reduction']>=.05 and
        index['feedback_stable']['clean']<=1.05*index[f]['clean'] and
        index['feedback_stable']['recovery_mean']<=1.05*index[f]['recovery_mean']
        for f in ['feedback_candidate','single60'])
    (root/'effects.json').write_text(json.dumps({'effects':effects,'repeat_seeds43_44':trigger,
        'interval_scope':'paired test trajectories at fixed seed42; not training-seed uncertainty'},indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    selected=['dual30','feedback_stable','single60','gru64','rkn30','parameter_ekf']
    colors=['#a8b2ba','#214e70','#566b79','#6b96ad','#23333e','#000000']
    styles=[':','-','-.','--','-',':']
    for family,color,style in zip(selected,colors,styles):
        s=summary[family]
        axes[0].plot([8,16,32,64],[s['gap'+str(l)]['missing']['standardized_mse'] for l in [8,16,32,64]],
            color=color,linestyle=style,marker='o',markersize=3,label=LABELS[family],linewidth=1.4)
        e=errors(family,'gap32').mean(0)
        axes[1].plot(np.arange(24,97),e[24:97],color=color,linestyle=style,linewidth=1.4)
        axes[2].plot(np.arange(24),e[72:96],color=color,linestyle=style,linewidth=1.4)
    axes[0].axvspan(48,68,color='#eef1f3',zorder=-1)
    axes[0].text(63,.97,'Unseen\nlength',transform=axes[0].get_xaxis_transform(),ha='center',va='top',fontsize=8)
    axes[0].set(xlabel='Missing observation steps',ylabel='Standardized state MSE',xticks=[8,16,32,64])
    axes[0].legend(frameon=False,fontsize=6.6)
    axes[1].axvspan(40,72,color='#e8edf1',zorder=-1);axes[1].set(xlabel='Sequence step',ylabel='Standardized state MSE')
    axes[2].set(xlabel='Steps after observations resume',ylabel='Standardized state MSE')
    for letter,ax in zip('abc',axes):
        ax.spines[['top','right']].set_visible(False);ax.text(-.14,1.03,letter,transform=ax.transAxes,fontweight='bold')
    fig.savefig(root/'confirmation-results.pdf');fig.savefig(root/'confirmation-results.png',dpi=180);plt.close(fig)
    print(json.dumps({'rows':rows,'effects':effects,'repeat_seeds43_44':trigger},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial',required=True);p.add_argument('--feedback',required=True)
    a=p.parse_args();run(a.initial,a.feedback)
