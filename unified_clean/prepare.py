"""Prepare official splits as per-task archives; retain the published MNIST split and permutation."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def speech(dest, source, task, steps):
    splits = {}
    for split in (['train', 'test'] if task == 'shd' else ['train', 'valid', 'test']):
        path = source / f'{task}_{split}.h5'
        with h5py.File(path) as f:
            y = f['labels'][:].astype(np.int64)
            speaker = f['extra/speaker'][:]
            x = np.lib.format.open_memmap(dest / f'{task}-{split}.npy', mode='w+', dtype='uint8',
                                          shape=(len(y), steps, 140))
            for begin in range(0, len(y), 256):
                times = f['spikes/times'][begin:begin+256]
                units = f['spikes/units'][begin:begin+256]
                for offset, (t, u) in enumerate(zip(times, units)):
                    t = t.astype(np.float64)
                    bins = np.zeros(len(t), dtype='int64')
                    if len(t) and t.max() > t.min():
                        bins = np.minimum(((t-t.min())/(t.max()-t.min())*steps).astype('int64'), steps-1)
                    count = np.bincount(bins*140 + u.astype('int64')//5, minlength=steps*140)
                    assert count.max() < 256 and count.sum() == len(t)
                    x[begin+offset] = count.reshape(steps, 140)
            x.flush()
            if task == 'shd' and split == 'train':
                for label, mask in [('train', speaker != 0), ('valid', speaker == 0)]:
                    splits[label+'_x'] = x[mask]
                    splits[label+'_y'] = y[mask]
                    assert len(np.unique(y[mask])) == 20
            else:
                splits[split+'_x'] = x
                splits[split+'_y'] = y
            print(task, split, x.shape, flush=True)
    np.savez_compressed(dest / (task+'.partial.npz'), **splits)
    (dest / (task+'.partial.npz')).replace(dest / (task+'.npz'))
    for path in dest.glob(task+'-*.npy'):
        path.unlink()


def gesture(dest, work):
    splits = {}
    for path in [work]:
        rows = json.loads((path/'manifest.json').read_text())['samples']
        for split, lo, hi in [('train', 1, 19), ('valid', 20, 23), ('test', 24, 29)]:
            samples = [r for r in rows if lo <= r['subject'] <= hi]
            if not samples:
                continue
            assert split+'_x' not in splits
            x = np.empty((len(samples),100,2,32,32), dtype='int16')
            for i, row in enumerate(samples):
                with np.load(path/row['file']) as z:
                    assert z['label'].item()==row['label'] and z['frames'].max() <= 32767
                    x[i] = z['frames']
            splits[split+'_x'] = x
            splits[split+'_y'] = np.array([r['label'] for r in samples],dtype='int64')
    assert [len(splits[k+'_y']) for k in ('train','valid','test')]==[901,176,264]
    np.savez_compressed(dest/'gesture.partial.npz', **splits)
    (dest/'gesture.partial.npz').replace(dest/'gesture.npz')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['shd', 'ssc', 'gesture'])
    parser.add_argument('source', type=Path, help='Official HDF5 directory or the pooled gesture cache')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == 'gesture':
        gesture(args.output, args.source)
    else:
        speech(args.output, args.source, args.task, 100 if args.task == 'shd' else 250)
