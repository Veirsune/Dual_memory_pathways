"""Independently score paired responses, summarize frozen runs, and plot training-seed variation."""
import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def count_responses(answers):
    assert answers.shape == (120, 2, 2, 2, 2) and np.isin(answers, [0, 1]).all()
    counts = {name: [] for name in ('repeat8', 'switch8', 'latest_rule_pair', 'decisive_vote_pair',
                                    'obsolete_rule_changes_choice', 'all16', 'per_query', 'balanced_accuracy')}
    for trial in answers:
        correct = {}
        positives = []
        negatives = []
        for old, new, vote, query in product(range(2), repeat=4):
            truth = new == vote == query
            result = trial[old, new, vote, query] == truth
            correct[old, new, vote, query] = result
            (positives if truth else negatives).append(result)
        counts['repeat8'].append(all(v for (o, n, _, _), v in correct.items() if o == n))
        counts['switch8'].append(all(v for (o, n, _, _), v in correct.items() if o != n))
        counts['all16'].append(all(correct.values()))
        counts['per_query'].extend(correct.values())
        counts['balanced_accuracy'].append((np.mean(positives) + np.mean(negatives)) / 2)
        for old, query in product(range(2), repeat=2):
            counts['latest_rule_pair'].append(all(correct[old, n, query, query] for n in (0, 1)))
            counts['decisive_vote_pair'].append(all(correct[old, query, v, query] for v in (0, 1)))
        for new, vote, query in product(range(2), repeat=3):
            counts['obsolete_rule_changes_choice'].append(trial[0, new, vote, query] != trial[1, new, vote, query])
    return {name: np.mean(values) for name, values in counts.items()}


def draw(folder, rows):
    series = [('dmp30', 'DMP', '#40464d', 's', '--'),
              ('prototype_recent', 'Two-frame control', '#8298a7', '^', ':'),
              ('prototype_hold', 'Persistent event memory', '#155985', 'o', '-'),
              ('gru64', 'GRU', '#abb1b5', 'D', '-.')]
    ages = [0, 4, 16]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9), sharey=True, layout='constrained')
    for ax, metric, title in zip(axes, ('repeat8', 'switch8'), ('Same rule repeated', 'Rule switched')):
        for family, label, color, marker, style in series:
            values = [[r[metric] * 100 for r in rows if r['family'] == family and r['age'] == age] for age in ages]
            ax.plot(ages, np.mean(values, axis=1), lw=2, color=color, marker=marker,
                    markersize=5, linestyle=style, label=label)
            if family == 'prototype_hold':
                ax.scatter(np.repeat(ages, 3) + np.tile([-.22, 0, .22], 3), np.ravel(values),
                           marker='|', s=70, color=color, alpha=.72, clip_on=False)
        ax.set(title=title, xticks=ages, xlim=(-.8, 16.8), ylim=(-4, 105),
               xlabel='Intervening decisions')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
    axes[0].set_ylabel('All eight judgments correct (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False, fontsize=8)
    fig.savefig(folder/'rule-update.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    rows = []
    for seed in (42, 43, 44):
        with (folder/f'seed-{seed}.csv').open() as file:
            recorded = list(csv.DictReader(file))
        assert len(recorded) == 18
        with np.load(folder/f'answers-{seed}.npz') as predictions:
            assert set(predictions.files) == {f"{r['family']}_age{r['age']}" for r in recorded}
            for row in recorded:
                metrics = count_responses(predictions[f"{row['family']}_age{row['age']}"])
                assert all(abs(metrics[k] - float(row[k])) < 1e-10 for k in metrics if k in row)
                rows.append(dict(family=row['family'], age=int(row['age']), seed=seed, **metrics))
    means = []
    for family, age in dict.fromkeys((r['family'], r['age']) for r in rows):
        group = [r for r in rows if r['family'] == family and r['age'] == age]
        assert len(group) == 3
        means.append(dict(family=family, age=age, **{m: np.mean([r[m] for r in group]) for m in metrics}))
    for filename, records in [('scores.csv', rows), ('means.csv', means)]:
        with (folder/filename).open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    draw(folder, rows)


if __name__ == '__main__':
    main()
