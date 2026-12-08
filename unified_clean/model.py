"""Matched fast pathways and dataset-specific input adapters for the fixed clean study."""
import json
from pathlib import Path

import torch
from torch import nn
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

from commit_memory.base_model import CausalPermission
from mnist_study.models import PixelCell, PixelPermission
from vision_tasks.models import GestureClassifier

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text())


ACTIVE_SEEDS = json.loads(Path(__file__).with_name('campaign.json').read_text())['active_seeds']
SHD_CONTROLS = ('single_vector_gate', 'single_scalar_gate', 'gdsm_scalar', 'gdsm_wide_scalar')


SHD_INCREMENT = ('dmp30', 'dmp30_plus30', 'dmp30_rank1_write')


def rank_one_write(kernel):
    """Start both trainable factors along the dominant LMU impulse direction."""
    dim = kernel.shape[0]
    encoder = nn.Linear(dim, 1, bias=False)
    decoder = nn.Linear(1, dim, bias=False)
    direction = torch.linalg.svd(kernel.double(), full_matrices=False).U[:, 0]
    direction = direction * direction[direction.abs().argmax()].sign()
    with torch.no_grad():
        encoder.weight.copy_(direction[None, :])
        decoder.weight.copy_(direction[:, None])
    return nn.Sequential(encoder, decoder)


class SequenceClassifier(nn.Module):
    def __init__(self, cfg, family, memory_dims=None, drive=None):
        super().__init__()
        self.family = family
        width = PROTOCOL['width']
        dims = PROTOCOL['slow_state_dimensions'][family] if memory_dims is None else memory_dims
        inputs = (cfg['inputs'], width)
        if not dims:
            self.fast = nn.ModuleList(nn.Linear(n, width) for n in inputs)
            self.lif = nn.ModuleList(MultiStepLIFNode(tau=2., detach_reset=True) for _ in inputs)
        else:
            variant = 'commit' if family == 'gdsm' else 'dmp'
            self.cells = nn.ModuleList(PixelCell(n,variant,width,dims[0],cfg['theta'],cfg['steps'],drive=drive) for n in inputs)
            if family == 'gdsm':
                self.permission = PixelPermission(dims[0]) if inputs[0]==1 else CausalPermission(dims[0],True)
                nn.init.zeros_(self.permission.net[-1].weight)
                nn.init.constant_(self.permission.net[-1].bias,2.)
        self.output = nn.Linear(width,cfg['classes'])

    def forward(self, x):
        functional.reset_net(self)
        if self.family == 'fsnn':
            for fc, lif in zip(self.fast, self.lif):
                x = lif(fc(x).transpose(0,1)).transpose(0,1)
        else:
            if hasattr(self, 'permission'):
                q = self.permission(x)
                if isinstance(q,tuple):
                    q = q[0]
                for cell, permission in zip(self.cells,q.chunk(2,dim=-1)):
                    cell.permission = permission
            for cell in self.cells:
                x = cell(x)
        return self.output(x)


def make_model(task, family, seed):
    memory_dims = None
    if family in SHD_INCREMENT:
        if task != 'shd':
            raise ValueError('The 30-dimensional incremental comparison is defined on SHD')
        if family == 'dmp30_rank1_write':
            model = make_model(task, 'dmp30_plus30', seed)
            for cell in model.cells:
                cell.stable_write = rank_one_write(cell.H)
            model.family = family
            return model
        if family == 'dmp30_plus30':
            base = make_model(task, 'dmp30', seed)
            model = SequenceClassifier(PROTOCOL['tasks'][task], 'gdsm', memory_dims=(30,30), drive='scalar')
            model.load_state_dict(base.state_dict(), strict=False)
            model.family = family
            return model
        memory_dims = (30,)
        family = 'dmp'
    if family in SHD_CONTROLS:
        if task != 'shd':
            raise ValueError('These additional controls are defined only for SHD')
        from .single_state import make_shd_control
        return make_shd_control(family, make_model(task, 'gdsm', seed), make_model(task, 'dmp', seed))
    cfg = PROTOCOL['tasks'][task]
    torch.manual_seed(seed)
    gesture = task=='gesture'
    if gesture:
        dims = PROTOCOL['slow_state_dimensions'][family]
        model = GestureClassifier(cfg['steps'],dims[0] if dims else 0,cfg['theta'],
                                  'commit' if family=='gdsm' else family)
        cells = [] if family=='fsnn' else [model.fc1]
        fast = [model.conv1,model.conv2,model.fc1 if family=='fsnn' else model.fc1.W_x,model.fc2]
    else:
        model = SequenceClassifier(cfg,family,memory_dims=memory_dims)
        cells = [] if family=='fsnn' else model.cells
        fast = list(model.fast if family=='fsnn' else [c.W_x for c in cells])+[model.output]
    # Reset only corresponding layers against the same RNG stream in all arms.
    torch.manual_seed(seed+1000)
    for module in fast:
        module.reset_parameters()
    torch.manual_seed(seed+2000)
    with torch.no_grad():
        for c in cells:
            scalar = nn.Linear(c.W_u.in_features,1)
            if family=='gdsm':
                scale = c.initial_row_scale
                c.W_u.weight.copy_(scale[:,None]*scalar.weight)
                c.W_u.bias.copy_(scale*scalar.bias)
            else:
                c.W_u.load_state_dict(scalar.state_dict())
    if memory_dims is not None:
        model.family = 'dmp30'
    return model
