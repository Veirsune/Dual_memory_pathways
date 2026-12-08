"""Verify the public checkpoints and independently score the saved test decisions."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with (RESULTS / 'training-inventory.csv').open() as handle:
        inventory = list(csv.DictReader(handle))
    assert len({row['checkpoint'] for row in inventory}) == len(inventory)
    for row in inventory:
        assert digest(ROOT / row['checkpoint']) == row['sha256'], row['checkpoint']
    print('Checkpoint counts:', dict(Counter(row['study'] for row in inventory)))
    for file in sorted((RESULTS / 'recognition').glob('*/*/*/result.json')):
        meta = json.loads(file.read_text())
        predictions = file.with_name('predictions.npz')
        assert digest(predictions) == meta['predictions_sha256']
        assert digest(file.with_name('best.pt')) == meta['best_sha256']
        with np.load(predictions) as data:
            actual = {key: int((data[key] == data['labels']).sum()) for key in data.files if key != 'labels'}
            assert len(data['labels']) == meta['test'] and actual == meta['test_correct']
        print(meta['task'], meta['family'], f"{100 * actual['clean'] / meta['test']:.2f}%")
    for file in sorted((RESULTS / 'retention/mixed').glob('*/results.json')):
        meta = json.loads(file.read_text())
        assert digest(file.with_name('final.pt')) == meta['final_sha256']
        for phase in ('pre', 'post'):
            path = file.with_name(phase + '.npz')
            assert digest(path) == meta[phase + '_sha256']
            with np.load(path) as data:
                assert {k: int((data[k] == data['labels']).sum()) for k in meta['metrics'][phase]} == meta['metrics'][phase]
    strong = json.loads((RESULTS / 'strong/comparison.json').read_text())
    with np.load(RESULTS / 'strong/predictions.npz') as data:
        assert {k: int((data[k] == data['labels']).sum()) for k in strong['official_hits']} == strong['official_hits']
    for seed in (42, 43, 44):
        with np.load(RESULTS / f'rules/replay/answers-{seed}.npz') as data:
            with (RESULTS / f'rules/replay/seed-{seed}.csv').open() as handle:
                for row in csv.DictReader(handle):
                    assert digest(RESULTS / 'rules/runs' / str(seed) / row['family'] / 'best.pt') == row['checkpoint']
                    # Axes are background, old rule, new rule, vote majority and query.
                    decisions = data[f"{row['family']}_age{row['age']}"]
                    old, new, vote, query = np.indices((2, 2, 2, 2))
                    truth = (new == vote) & (vote == query)
                    correct = decisions == truth
                    for name, mask in [('repeat8', old == new), ('switch8', old != new)]:
                        assert np.isclose(correct[:, mask].all(axis=1).mean(), float(row[name]))
    print('All hashes and archived recognition, retention, strong SHD and paired rule decisions passed.')


if __name__ == '__main__':
    main()
