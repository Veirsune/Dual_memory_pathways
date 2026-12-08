"""Signed event writes to a layer-shared state, with matched architectural controls."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from commit_memory.base_model import affine_scan, delay, features
from continuous_observation.models import MotionCell


EVENT_FAMILIES = ('event_hold','event_recent','event_soft','event_dense','candidate_hold')


def signed_events(gate, feature_scale, x, soft=False):
    stats = features(x,delay(x),feature_scale)
    history = delay(affine_scan(torch.full_like(stats,.8), .2*stats))
    drive = gate(torch.cat((stats,history,x),-1))
    positive = (drive-1.).sigmoid()
    negative = (-drive-1.).sigmoid()
    if not soft:
        positive = (drive>=1.).to(x.dtype) + (positive-positive.detach())
        negative = (drive<=-1.).to(x.dtype) + (negative-negative.detach())
    return positive+negative, positive-negative


class EventMemoryCell(MotionCell):
    def __init__(self, channels, family):
        super().__init__(channels, 'dual', 30)
        self.write_variant = family
        self.gate = nn.Linear(8 + channels, self.memory_size)
        self.stable_modulates_candidate = True
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()
            self.read_m.weight.zero_()
            weights = self.gate.weight[:, 8:]
            if family == 'event_dense':
                # Same norm as two coefficients +2 and -2 in every row.
                weights.copy_(F.normalize(torch.randn_like(weights), dim=1)*math.sqrt(8.))
            else:
                # Every ordered input-channel pair has the same chance. For six
                # channels and 30 coordinates every ordered pair appears once.
                pairs = torch.nonzero(~torch.eye(channels,dtype=torch.bool))
                selected = torch.randperm(len(pairs))[:self.memory_size]
                if len(selected) != self.memory_size:
                    raise ValueError('Insufficient distinct channel pairs for the configured memory')
                rows = torch.arange(self.memory_size)
                weights[rows,pairs[selected,0]] = 2.
                weights[rows,pairs[selected,1]] = -2.

    def events(self, x):
        return signed_events(self.gate, self.feature_scale, x, self.write_variant == 'event_soft')

    def stable_current(self, candidate_read, stable_state):
        if self.write_variant == 'direct_read':
            return (1 + (candidate_read-self.weight.bias))*self.read_m(stable_state)
        return super().stable_current(candidate_read, stable_state)

    def forward(self, x, availability):
        p = self.candidate(self.drive_input(x))
        write, value = self.events(x)
        keep = 1-write
        if self.write_variant == 'event_recent':
            m = value + keep*delay(value)
        elif self.write_variant == 'candidate_hold':
            m = affine_scan(keep, write*delay(p))
        else:
            m = affine_scan(keep, value)
        candidate = self.weight(p)
        current = self.W_x(x) + candidate + self.stable_current(candidate,m)
        self.last_state, self.last_stable, self.last_gate = p.detach(), m.detach(), write.detach()
        return self.f_x(current.transpose(0,1)).transpose(0,1).contiguous()
