"""One pre-specified structural test with the unchanged training procedure."""
import argparse
import torch
from . import train as trainer
from .models import resources as original_resources
from .predictive import create_predictive

def factory(family,seed,device,calibration=None):
    return create_predictive(seed=seed,device=device,calibration=calibration,
                             feedback_source='stable' if family=='feedback_stable' else 'candidate')

def resources(model,family):
    result=original_resources(model,'dual30')
    result['transition_feedback']='stable' if family=='feedback_stable' else 'candidate'
    result['added_feedback_parameters']=1800
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True)
    p.add_argument('--family',choices=['feedback_stable','feedback_candidate'],required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    trainer.create=factory;trainer.resources=resources;trainer.train(a)
