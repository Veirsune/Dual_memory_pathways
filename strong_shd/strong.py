"""Two memory alternatives on the archived SHD classifier, initialized from its cold start."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from .accuracy_model import AccuracyModel
from .snn import calibrate, copy_common, seed_all
from mnist_study.models import PixelCell
from unified_clean.model import rank_one_write
from unified_clean.single_state import SingleStateCell
from commit_memory.base_model import CausalPermission

HERE = Path(__file__).resolve().parent
SEED = 201
ARMS = ('single_gate30', 'dual_rank1_15_15')

class StrongGated(nn.Module):
    def __init__(self, family, base):
        super().__init__()
        if family not in ARMS:
            raise ValueError(family)
        self.dual = family == 'dual_rank1_15_15'
        self.drop = base.rnn_drop
        self.output = base.dense
        # The extra modules cannot perturb the RNG used for minibatches or dropout.
        seed_all(SEED + 10000)
        self.permission = CausalPermission(15 if self.dual else 30, True)
        nn.init.zeros_(self.permission.net[-1].weight)
        nn.init.constant_(self.permission.net[-1].bias, 2.)
        self.cells = nn.ModuleList()
        for ref in base.cells():
            width = ref.hidden_size
            template = PixelCell(ref.W_x.in_features, 'commit', width, 15, ref.theta,
                                 ref.seq_len, drive='scalar' if self.dual else 'vector')
            template.W_x = ref.W_x
            template.f_x = ref.f_x
            if self.dual:
                template.W_u = ref.W_u
                with torch.no_grad():
                    template.weight.weight.copy_(ref.weight.weight[:, :15])
                    template.weight.bias.copy_(ref.weight.bias)
                template.stable_write = rank_one_write(template.H)
                cell = template
            else:
                cell = SingleStateCell(template, ref)
                cell.mix = None
                cell.W_u = ref.W_u
                cell.B.copy_(ref.B)
                cell.read = ref.weight
            self.cells.append(cell)

    def forward(self,x):
        permission, _ = self.permission(x)
        for i,(cell, mask) in enumerate(zip(self.cells, permission.chunk(2,dim=-1))):
            if i:
                x = self.drop(x)
            if self.dual:
                cell.permission = mask
                x = cell(x)
            else:
                x = cell(x, mask)
        return self.output(x).mean(1)
