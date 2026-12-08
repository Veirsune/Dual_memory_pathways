"""Two predefined feedback controls for the existing 30+30 MotionSNN.

Both add exactly one zero-initialized 30x30 weight per layer. With C=W/30,
the stable-source model adds C m_(t-1) to the candidate transition; the
candidate-source control adds C p_(t-1). Gates, scalar input drive, stable
write, fast pathway and output decoder are inherited from create('dual30').
There is no search over normalization, gate settings, or additional states.

The coupled transition need not remain stable after C learns. The fixed 1/30
scale is an initialization/parameterization convention, not a stability bound.
The custom backward implements first derivatives only. The existing streaming
adapter is intentionally incompatible with these new feedback cells.
"""

from typing import Optional

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from commit_memory.base_model import affine_scan, delay, features
from .models import create


FEEDBACK_SOURCES = ('stable', 'candidate')


@torch.jit.script
def _predictive_scan(u: torch.Tensor, g: torch.Tensor, A: torch.Tensor,
                     B: torch.Tensor, C: torch.Tensor, stable_feedback: bool):
    p = torch.zeros((u.shape[0], A.shape[0]), dtype=u.dtype, device=u.device)
    m = torch.zeros_like(p)
    candidates = torch.jit.annotate(list[torch.Tensor], [])
    memories = torch.jit.annotate(list[torch.Tensor], [])
    for t in range(u.shape[1]):
        previous_p, previous_m = p, m
        source = previous_m if stable_feedback else previous_p
        p = (torch.nn.functional.linear(previous_p, A) + u[:, t] * B[:, 0]
             + torch.nn.functional.linear(source, C))
        m = (1 - g[:, t]) * previous_m + g[:, t] * previous_p
        candidates.append(p)
        memories.append(m)
    return torch.stack(candidates, 1), torch.stack(memories, 1)


@torch.jit.script
def _predictive_backward(dp: Optional[torch.Tensor], dm: Optional[torch.Tensor],
                         u: torch.Tensor, g: torch.Tensor, A: torch.Tensor,
                         B: torch.Tensor, C: torch.Tensor, p: torch.Tensor,
                         m: torch.Tensor, stable_feedback: bool):
    du, dg, dC = torch.zeros_like(u), torch.zeros_like(g), torch.zeros_like(C)
    carry_p, carry_m = torch.zeros_like(p[:, 0]), torch.zeros_like(m[:, 0])
    zero = torch.zeros_like(carry_p)
    for k in range(u.shape[1]):
        t = u.shape[1] - 1 - k
        total_p = carry_p if dp is None else carry_p + dp[:, t]
        total_m = carry_m if dm is None else carry_m + dm[:, t]
        previous_p = p[:, t - 1] if t > 0 else zero
        previous_m = m[:, t - 1] if t > 0 else zero
        source = previous_m if stable_feedback else previous_p
        du[:, t] = (total_p * B[:, 0]).sum(-1, keepdim=True)
        dg[:, t] = total_m * (previous_p - previous_m)
        dC = dC + torch.mm(total_p.t(), source)
        carry_p = torch.nn.functional.linear(total_p, A.t()) + total_m * g[:, t]
        carry_m = total_m * (1 - g[:, t])
        feedback_gradient = torch.nn.functional.linear(total_p, C.t())
        if stable_feedback:
            carry_m = carry_m + feedback_gradient
        else:
            carry_p = carry_p + feedback_gradient
    return du, dg, dC


class PredictiveLMU(torch.autograd.Function):
    """Linear-time joint p/m recurrence; A and B are fixed, C is trainable."""

    @staticmethod
    def forward(ctx, u, g, A, B, C, stable_feedback):
        if u.ndim != 3 or u.shape[-1] != 1 or u.shape[1] == 0:
            raise ValueError('Expected a nonempty scalar-drive sequence [batch,time,1]')
        dimension = A.shape[0]
        if A.shape != (dimension, dimension) or B.shape != (dimension, 1) or C.shape != A.shape:
            raise ValueError('Expected square A/C and a scalar-input B')
        if g.shape != (u.shape[0], u.shape[1], dimension):
            raise ValueError('Gate shape must be [batch,time,memory_dimension]')
        if A.requires_grad or B.requires_grad:
            raise ValueError('A and B must remain fixed')
        p, m = _predictive_scan(u, g, A, B, C, stable_feedback)
        ctx.save_for_backward(u, g, A, B, C, p, m)
        ctx.stable_feedback = stable_feedback
        ctx.set_materialize_grads(False)
        return p, m

    @staticmethod
    @once_differentiable
    def backward(ctx, dp, dm):
        u, g, A, B, C, p, m = ctx.saved_tensors
        du, dg, dC = _predictive_backward(dp, dm, u, g, A, B, C, p, m, ctx.stable_feedback)
        return du, dg, None, None, dC, None


class PredictiveCell(nn.Module):
    """Reuse an initialized dual MotionCell and add only its feedback weight."""

    def __init__(self, base, feedback_source):
        super().__init__()
        if feedback_source not in FEEDBACK_SOURCES:
            raise ValueError(f'feedback_source must be one of {FEEDBACK_SOURCES}')
        if base.family != 'dual' or base.drive != 'scalar' or base.memory_size != 30:
            raise ValueError('Expected the existing scalar-drive dual30 cell')
        self.base = base
        self.feedback_source = feedback_source
        self.feedback_weight = nn.Parameter(torch.zeros_like(base.A))
        self.memory_size = base.memory_size
        self.hidden_size = base.hidden_size
        # Do not let the old streaming implementation silently omit feedback.
        self.family = 'predictive'
        self.intervention = None
        self.last_state = self.last_stable = self.last_gate = None

    def forward(self, x, availability):
        if self.intervention is not None or self.base.intervention is not None:
            raise NotImplementedError('External clear/freeze interventions are not part of this feedback training kernel')
        base = self.base
        u = base.drive_input(x)
        f = features(x, delay(x), base.feature_scale)
        e = delay(affine_scan(torch.full_like(f, .8), .2 * f))
        gate = base.write_gate(base.gate(torch.cat((f, e, availability), -1)))
        C = self.feedback_weight / self.memory_size
        p, m = PredictiveLMU.apply(u, gate, base.A, base.B, C, self.feedback_source == 'stable')
        current = base.W_x(x) + base.weight(p)
        current = current + base.read_m(m)
        self.last_state = base.last_state = p.detach()
        self.last_stable = base.last_stable = m.detach()
        self.last_gate = base.last_gate = gate.detach()
        return base.f_x(current.transpose(0, 1)).transpose(0, 1).contiguous()


def create_predictive(seed=42, device='cpu', calibration=None, feedback_source='stable'):
    """Create a MotionSNN with one of the two fixed, parameter-matched controls.

    All original parameter values are taken from the public dual30 cold start,
    including its optional label-free calibration. Both C and read_m start at
    zero. Only cells are wrapped; MotionSNN.forward and its decoder are reused.
    Added trainable parameters: 2*30*30=1800. Persistent float state: 390.
    """
    if feedback_source not in FEEDBACK_SOURCES:
        raise ValueError(f'feedback_source must be one of {FEEDBACK_SOURCES}')
    model = create('dual30', seed=seed, device=device, calibration=calibration)
    model.cells = nn.ModuleList(PredictiveCell(cell, feedback_source) for cell in model.cells)
    model.feedback_source = feedback_source
    model.feedback_normalization = 30
    return model
