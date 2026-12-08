"""Spring-damper dynamics from ALRhub/rkn_share, with independent causal gaps.

This is a low-dimensional adaptation of the public repository's filtering sanity
test, not a reproduction of the ICML image benchmark. The world advances on
every step; missing measurements are removed, never inserted or replayed.
"""
from pathlib import Path
import json
import numpy as np


def dynamics(mass):
    mass = np.asarray(mass)
    a = np.zeros((*mass.shape, 4, 4), dtype=np.float64)
    a[..., 0, 0] = a[..., 1, 1] = 1.
    a[..., 0, 2] = a[..., 1, 3] = 1.
    a[..., 2, 0] = a[..., 3, 1] = -1. / mass
    a[..., 2, 2] = a[..., 3, 3] = .99
    return a


def trajectories(n, seed, steps=128, mode='mixed'):
    rng = np.random.default_rng(seed)
    mass = np.full(n, 100.)
    if mode in ('mixed', 'variable', 'switch'):
        varied = rng.uniform(60., 160., n)
        mass = np.where(rng.random(n) < .5, mass, varied) if mode == 'mixed' else varied
    state = rng.normal(size=(n, 4)) * np.array([.5, .5, .05, .05])
    truth = np.empty((n, steps, 4))
    masses = np.broadcast_to(mass[:, None], (n, steps)).copy()
    if mode == 'switch':
        # An unannounced physical change after the longest ordinary gap ends.
        masses[:, 80:] = rng.uniform(60., 160., n)[:, None]
    for t in range(steps):
        state = np.einsum('bij,bj->bi', dynamics(masses[:, t]), state)
        state += rng.normal(0., .01, (n, 4))
        truth[:, t] = state
    observations = truth[..., :2] + rng.normal(0., .1, (n, steps, 2))
    return truth.astype('float32'), observations.astype('float32'), masses.astype('float32')


def make_mask(n, steps, seed, gap=None):
    rng = np.random.default_rng(seed)
    if gap is None:
        lengths = rng.choice([0, 8, 16, 32], n)
        starts = rng.integers(40, 57, n)
    else:
        lengths = np.full(n, gap)
        starts = np.full(n, 40)
    clock = np.arange(steps)[None]
    valid = ~((clock >= starts[:, None]) & (clock < (starts + lengths)[:, None]))
    return valid, starts, lengths


def encode(observations, valid, obs_scale):
    z = observations / np.asarray(obs_scale,dtype=np.float32)
    # Reversible sign splitting, valid measured zero differs from a missing frame.
    values = np.concatenate([np.maximum(z, 0), np.maximum(-z, 0)], axis=-1)
    values *= valid[..., None]
    elapsed = np.zeros(valid.shape, dtype=np.float32)
    for t in range(valid.shape[1]):
        elapsed[:, t] = np.where(valid[:, t], 0, (elapsed[:, t-1] if t else 0) + 1)
    # Fixed time unit, not the unknown eventual length of a missing interval.
    return np.concatenate([values, valid[..., None], elapsed[..., None]/32.], -1).astype('float32')


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    z, y, mass = trajectories(4096, 271127)
    mean = z.mean(axis=(0, 1))
    scale = z.std(axis=(0, 1))
    obs_scale = y.std(axis=(0, 1))
    meta = dict(source='https://github.com/ALRhub/rkn_share/blob/master/tests/spring_damper/SpringDamper.py',
                adaptation='independent batch RNG; 128 steps; mixed episode masses; block observation loss',
                mean=mean.tolist(), scale=scale.tolist(), obs_scale=obs_scale.tolist(),
                q=.01**2, r=.1**2, initial_covariance=[.25, .25, .0025, .0025])
    (destination/'normalization.json').write_text(json.dumps(meta, indent=2)+'\n')
    for split,n,seed in [('train',4096,271127),('validation',512,271128),('test',1024,271129)]:
        truth, obs, mass = trajectories(n, seed)
        valid, starts, lengths = make_mask(n,128,seed+1000)
        np.savez_compressed(destination/(split+'.npz'),
                            x=encode(obs,valid,obs_scale),target=(truth-mean)/scale,
                            truth=truth,observations=obs,valid=valid,starts=starts,lengths=lengths,masses=mass)


def evaluation_cases(destination):
    destination=Path(destination)
    norm=json.loads((destination/'normalization.json').read_text())
    base=np.load(destination/'test.npz')
    for gap in (0,8,16,32,64):
        valid,starts,lengths=make_mask(len(base['truth']),128,0,gap)
        yield f'gap{gap}',dict(x=encode(base['observations'],valid,np.array(norm['obs_scale'])),
            target=base['target'],truth=base['truth'],observations=base['observations'],
            valid=valid,starts=starts,lengths=lengths,masses=base['masses'])
    truth,obs,mass=trajectories(1024,271130,mode='switch')
    valid,starts,lengths=make_mask(1024,128,0,32)
    yield 'switch',dict(x=encode(obs,valid,np.array(norm['obs_scale'])),
        target=(truth-np.array(norm['mean']))/np.array(norm['scale']),truth=truth,observations=obs,
        valid=valid,starts=starts,lengths=lengths,masses=mass)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('destination');prepare(p.parse_args().destination)
