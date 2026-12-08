"""Separate pre-gap recognition from conditional retention on matched SHD utterances."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load(study, family, phase):
    folder = study/'mixed'/family
    info = json.loads((folder/'results.json').read_text())
    path = folder/f'{phase}.npz'
    assert info['seed'] == 42 and info['epochs'] == 12
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info[f'{phase}_sha256']
    with np.load(path) as data:
        labels = data['labels']
        correct = {name:data[name] == labels for name in info['metrics'][phase]}
    assert len(labels) == info['official_test'] == 2264
    assert {k:int(v.sum()) for k,v in correct.items()} == info['metrics'][phase]
    return labels, correct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    rows = []
    for phase in ('pre','post'):
        for drive, single, dual in [('scalar','single_scalar_gate','gdsm_scalar'),
                                    ('vector','single_vector_gate','gdsm')]:
            y, a = load(args.study,single,phase)
            z, b = load(args.study,dual,phase)
            assert np.array_equal(y,z)
            common = a['clean_last20'] & b['clean_last20']
            for tail in ('silence80','noise80'):
                first, second = a[tail], b[tail]
                both = int((common & first & second).sum())
                single_only = int((common & first & ~second).sum())
                dual_only = int((common & ~first & second).sum())
                neither = int((common & ~first & ~second).sum())
                assert both + single_only + dual_only + neither == int(common.sum())
                rows.append(dict(phase=phase,drive=drive,tail=tail,n=len(y),
                                 single_before=int(a['clean_last20'].sum()),dual_before=int(b['clean_last20'].sum()),
                                 single_after=int(first.sum()),dual_after=int(second.sum()),
                                 common_before=int(common.sum()),both_after=both,single_only=single_only,
                                 dual_only=dual_only,neither_after=neither))
    with args.output.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
