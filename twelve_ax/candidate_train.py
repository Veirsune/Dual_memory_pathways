"""Fit and verify the pre-specified candidate comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .candidate_models import candidate_model
from .evidence_data import study_splits
from .train import fit


def verify(root, spec, device):
    (x, labels), _ = study_splits(spec, 'cpu')
    calibration = x[:128]
    assert (labels[x == 30] == -100).all()
    expectations = {}
    reference = candidate_model('prototype_hold', 42, device, calibration)
    sample = calibration[:16].to(device)
    for family in spec['families']:
        model = candidate_model(family, 42, device, calibration)
        count = sum(p.numel() for p in model.parameters())
        outputs = model(sample)
        assert outputs.shape == (*sample.shape, 2) and torch.isfinite(outputs).all()
        probe = sample.clone()
        probe[:, 8:] = (probe[:, 8:]+3) % 30
        torch.testing.assert_close(model(probe)[:, :8], outputs[:, :8], rtol=1e-5, atol=1e-5)
        if family in ('event_only', 'static_event'):
            for cell, other in zip(model.cells, reference.cells):
                assert torch.equal(cell.gate.weight, other.gate.weight)
                assert torch.equal(cell.gate.bias, other.gate.bias)
                assert not hasattr(cell, 'A') and not hasattr(cell, 'candidate')
            with torch.no_grad():
                for cell in model.cells:
                    cell.read_m.weight.fill_(.01)
            model(sample).square().mean().backward()
            for cell in model.cells:
                parameters = [cell.gate.weight, cell.read_m.weight]
                if family == 'static_event':
                    parameters.extend([cell.frame_input.weight, cell.weight.weight])
                assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
                           for p in parameters)
        expectations[family] = count
    assert expectations['event_only'] < sum(p.numel() for p in reference.parameters()) < expectations['static_event']
    note = dict(families=expectations, training_shape=list(x.shape), labels=int((labels>=0).sum()),
                paired_initial_detectors=True, controls_have_no_recurrent_candidate=True)
    (root/f'verified-{device}.json').write_text(json.dumps(note, indent=2)+'\n')
    print(note, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--family')
    p.add_argument('--seed', type=int)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    s = json.loads((a.root/'protocol.json').read_text())
    if a.verify:
        verify(a.root, s, a.device)
    else:
        fit(a.root, a.family, a.seed, a.device, study_splits(s, a.device), candidate_model)
