"""Persistent event memories with either a recurrent, instantaneous, or absent candidate."""
import torch
from torch import nn
from spikingjelly.clock_driven import functional

from commit_memory.base_model import affine_scan
from mnist_study.models import backend
from .event_memory import signed_events
from .population import population_model
from .prototype_memory import FAMILIES, prototype_model


class SingleStateCell(nn.Module):
    def __init__(self, source, static_features):
        super().__init__()
        self.W_x = source.W_x
        self.read_m = source.read_m
        self.gate = source.gate
        self.f_x = source.f_x
        self.register_buffer('feature_scale', source.feature_scale)
        if static_features:
            self.frame_input = nn.Linear(self.W_x.in_features, source.memory_size)
            self.weight = source.weight

    def cold_current(self, inputs):
        fast = self.W_x(inputs)
        if hasattr(self, 'frame_input'):
            return fast + self.weight(self.frame_input(inputs).relu())
        return fast

    def forward(self, inputs, availability):
        write, value = signed_events(self.gate, self.feature_scale, inputs)
        memory = affine_scan(1-write, value)
        stable = self.read_m(memory)
        fast = self.W_x(inputs)
        if hasattr(self, 'frame_input'):
            frame = self.weight(self.frame_input(inputs).relu())
            current = fast + frame + (frame-self.weight.bias)*stable
        else:
            current = fast + (1+fast)*stable
        self.last_gate, self.last_stable = write.detach(), memory.detach()
        return self.f_x(current.transpose(0, 1)).transpose(0, 1).contiguous()


def candidate_model(family, seed, device, calibration=None):
    if family in ('direct_read_ordinary', 'direct_read_evidence'):
        model = prototype_model('prototype_hold', seed, device, calibration)
        for cell in model.cells:
            cell.write_variant = 'direct_read'
        return model
    if family in FAMILIES:
        return prototype_model(family, seed, device, calibration)
    if family in ('dmp30', 'gru64'):
        return population_model(family, seed, device, calibration)
    if family not in ('event_only', 'static_event'):
        raise ValueError(f'Unknown candidate comparison {family!r}')
    model = prototype_model('prototype_hold', seed, device, calibration)
    torch.manual_seed(seed + 19000)
    model.cells = nn.ModuleList([SingleStateCell(cell, family == 'static_event') for cell in model.cells])
    model = backend(model, device)
    if calibration is not None:
        calibration = calibration.to(device)
        with torch.no_grad():
            streams = model.encode(calibration)
            valid = calibration.ne(len(model.alphabet)-1).repeat_interleave(3, dim=1)
            for cell in model.cells:
                current = cell.cold_current(streams)
                cell.W_x.bias.add_(1 - torch.quantile(current[valid], .8))
                streams = cell(streams, streams)
            functional.reset_net(model)
    return model
