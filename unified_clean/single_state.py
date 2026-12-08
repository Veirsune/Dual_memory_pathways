"""Matched SHD controls for write width and single- versus dual-state updates."""
import torch
from torch import nn
from spikingjelly.clock_driven import functional

from commit_memory.base_model import SelectiveLMU, affine_scan, delay, features


class SingleStateCell(nn.Module):
    def __init__(self, dual, original):
        super().__init__()
        # Both reference modules come from freshly initialized seed-matched models.
        self.W_x = dual.W_x
        self.W_u = dual.W_u
        self.spike = dual.f_x
        self.activate = dual.f_u
        rank = self.W_u.out_features
        size = original.A.shape[0]
        assert size == 2 * rank
        self.mix = nn.Linear(rank, rank, bias=False)
        self.gate = nn.Linear(dual.gate.in_features, size)
        self.read = nn.Linear(size, dual.weight.out_features)
        with torch.no_grad():
            nn.init.eye_(self.mix.weight)
            self.gate.weight.copy_(dual.gate.weight.repeat(2, 1))
            self.gate.bias.copy_(dual.gate.bias.repeat(2))
            self.read.weight.copy_(torch.cat((dual.weight.weight, dual.read_m.weight), dim=1))
            self.read.bias.copy_(dual.weight.bias)

        self.register_buffer('A', original.A.clone())
        self.register_buffer('B', original.B / dual.initial_row_scale.repeat(2)[:, None])
        self.register_buffer('feature_scale', dual.feature_scale.clone())
        self.register_buffer('decay', dual.evidence_decay.clone())
        self.threshold = dual.gate_threshold

    def forward(self, x, permission):
        # Same 20 learned input features as GDSM. A small linear map supplies
        # another 20 combinations without a second full projection of the input.
        projection = self.W_u(x)
        if self.mix is not None:
            projection = torch.cat((projection, self.mix(projection)), dim=-1)
        drive = self.activate(projection)

        stats = features(x, delay(x), self.feature_scale)
        past = delay(affine_scan(torch.ones_like(stats) * self.decay, (1 - self.decay) * stats))
        soft = self.gate(torch.cat((stats, past), dim=-1)).sigmoid()
        clipped = soft * (soft >= self.threshold)
        gate = (clipped.detach() + soft - soft.detach()) * permission

        state = SelectiveLMU.apply(drive, gate, self.A, self.B)
        current = self.W_x(x) + self.read(state)
        return self.spike(current.transpose(0, 1)).transpose(0, 1).contiguous()


class SingleStateClassifier(nn.Module):
    def __init__(self, dual, original):
        super().__init__()
        self.family = 'single_vector_gate'
        self.output = dual.output
        self.cells = nn.ModuleList(SingleStateCell(d, o) for d, o in zip(dual.cells, original.cells))
        self.permission = dual.permission
        old = self.permission.net[-1]
        new = nn.Linear(old.in_features, 2 * old.out_features)
        # Each layer starts with the same permission logits as its GDSM counterpart.
        with torch.no_grad():
            for dest, src in zip(new.weight.chunk(2), old.weight.chunk(2)):
                dest.copy_(src.repeat(2, 1))
            for dest, src in zip(new.bias.chunk(2), old.bias.chunk(2)):
                dest.copy_(src.repeat(2))
        self.permission.net[-1] = new

    def forward(self, x):
        functional.reset_net(self)
        permission, _ = self.permission(x)
        for cell, mask in zip(self.cells, permission.chunk(2, dim=-1)):
            x = cell(x, mask)
        return self.output(x)


def make_shd_control(family, dual, original):
    if family in ('single_vector_gate', 'single_scalar_gate'):
        model = SingleStateClassifier(dual, original)
    else:
        model = dual
    model.family = family
    if family == 'single_vector_gate':
        return model

    for cell, dmp in zip(model.cells, original.cells):
        if family == 'gdsm_wide_scalar':
            # Learn 20 nonlinear channel features as in the vector arm. Mix
            # them down to ONE scalar before the standard scalar LMU update.
            cell.drive = 'wide_scalar'
            width = cell.W_u.out_features
            cell.reduce_u = nn.Linear(width, 1)
            with torch.no_grad():
                cell.reduce_u.weight.copy_((width * cell.initial_row_scale).reciprocal()[None])
                cell.reduce_u.bias.zero_()
        else:
            cell.W_u = dmp.W_u
            if family == 'single_scalar_gate':
                cell.mix = None
                cell.B.copy_(dmp.B)
            else:
                cell.drive = 'scalar'
    return model
