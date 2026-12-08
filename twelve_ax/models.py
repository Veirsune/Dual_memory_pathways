"""Classification heads over the motion study's existing LMU/LIF cells."""
import torch
from torch import nn
from spikingjelly.clock_driven import functional

from continuous_observation.models import MotionCell
from mnist_study.models import backend
from .data import HOLD
from .event_memory import EVENT_FAMILIES, EventMemoryCell


class RuleClassifier(nn.Module):
    def __init__(self, family, alphabet=None):
        super().__init__()
        if alphabet is None:
            alphabet = torch.cat((torch.eye(6), torch.zeros(1, 6)))
        self.register_buffer('alphabet', alphabet.clone())
        inputs = alphabet.shape[1]
        if family == 'gru64':
            self.rnn = nn.GRU(inputs, 64, batch_first=True)
            self.head = nn.Linear(64, 2)
            return
        kind = 'dmp' if family == 'dmp30' else 'dual'
        self.cells = nn.ModuleList()
        for channels in (inputs, 128):
            if family in EVENT_FAMILIES or family == 'event_fixed':
                cell = EventMemoryCell(channels, 'event_hold' if family == 'event_fixed' else family)
                if family == 'event_fixed':
                    cell.gate.requires_grad_(False)
                self.cells.append(cell)
                continue
            cell = MotionCell(channels, kind, 30)
            if kind == 'dual':
                # Both architectures see the layer input, including symbol identity.
                cell.gate = nn.Linear(8 + channels, 30)
                nn.init.zeros_(cell.gate.weight)
                nn.init.zeros_(cell.gate.bias)
                nn.init.zeros_(cell.read_m.weight)
                cell.stable_modulates_candidate = True
                if family == 'two_step_gain30':
                    cell.read_source = 'two_step'
            self.cells.append(cell)
        self.head = nn.Linear(128, 2)

    def encode(self, tokens):
        return self.alphabet[tokens].repeat_interleave(HOLD, dim=1)

    def forward(self, tokens):
        x = self.encode(tokens)
        if hasattr(self, 'rnn'):
            x, _ = self.rnn(x)
        else:
            functional.reset_net(self)
            for cell in self.cells:
                x = cell(x, x)
        return self.head(x).reshape(len(tokens), tokens.shape[1], HOLD, 2).mean(2)


def create(family, seed, device, calibration=None, alphabet=None):
    torch.manual_seed(seed)
    if family == 'gru64':
        return RuleClassifier(family, alphabet).to(device)
    reference = RuleClassifier('dmp30', alphabet)
    if calibration is not None:
        with torch.no_grad():
            data = reference.encode(calibration)
            valid = calibration.ne(len(reference.alphabet)-1).repeat_interleave(HOLD, dim=1)
            for cell in reference.cells:
                current = cell.W_x(data) + cell.weight(cell.candidate(cell.drive_input(data)))
                cell.W_x.bias.add_(1 - torch.quantile(current[valid], .8))
                data = cell(data, data)
            functional.reset_net(reference)
    if family == 'dmp30':
        model = reference
    else:
        torch.manual_seed(seed + 10000)
        model = RuleClassifier(family, alphabet)
        state = model.state_dict()
        state.update(reference.state_dict())
        model.load_state_dict(state)
    return backend(model, device)
