"""Variable distributed binary observations of the same six 12AX symbols."""
from itertools import combinations, permutations

import numpy as np
import torch

from .data import training_set
from .extrapolate import case_pair
from .models import create


PAIRS = list(combinations(range(6),2))


def alphabet():
    code = torch.zeros(31,len(PAIRS))
    for symbol in range(6):
        active = [j for j,pair in enumerate(PAIRS) if symbol in pair]
        for drop,channel in enumerate(active):
            code[5*symbol+drop,active] = 1.
            code[5*symbol+drop,channel] = 0.
    return code


def population_model(family,seed,device,calibration=None):
    return create(family,seed,device,calibration,alphabet())


def encode(tokens,offsets):
    return np.where(tokens==6,30,5*tokens+offsets)


def splits(p,device):
    data=[]
    for split,noise_key in [('train','training_code_seed'),('validation','validation_code_seed')]:
        tokens,labels=training_set(p[split],p[split+'_seed'])
        offsets=np.random.default_rng(p[noise_key]).integers(5,size=tokens.shape)
        data.append((torch.from_numpy(encode(tokens,offsets)).to(device),torch.from_numpy(labels).to(device)))
    return data


def paired_observations(spec,seed):
    cases=case_pair(spec)
    long_tokens,long_last=cases[max(cases)]
    n=spec['histories']
    common=np.random.default_rng(seed).integers(5,size=(n,long_tokens.shape[1]))
    result={}
    for lag,(tokens,last) in cases.items():
        offsets=common[:,:tokens.shape[1]].copy()
        h=np.arange(n)
        for shift in (0,1):
            offsets[h,last[::8]-shift]=common[h,long_last[::8]-shift]
        result[lag]=(encode(tokens,np.repeat(offsets,8,axis=0)),last)
    return result


def codec_checks():
    a=alphabet().numpy()[:30]
    assert np.all(a.sum(1)==4) and len(np.unique(a,axis=0))==30
    for idx,pattern in enumerate(a):
        possible=set(range(6))
        for channel in np.flatnonzero(pattern): possible.intersection_update(PAIRS[channel])
        assert possible=={idx//5}
    # Exhaust all signed channel pairs, including those not selected initially.
    full_rule_pairs=0
    for plus,minus in permutations(range(a.shape[1]),2):
        votes=(a[:,plus]-a[:,minus]).reshape(6,5)
        separates=(np.all(votes[0]==1) and np.all(votes[1]==-1)) or (
                   np.all(votes[0]==-1) and np.all(votes[1]==1))
        full_rule_pairs+=int(separates and np.all(votes[2:]==0))
    return dict(patterns=30,channels=a.shape[1],active_per_pattern=4,possible_ordered_channel_pairs=210,
                single_initial_pairs_exactly_encoding_rule=full_rule_pairs)
