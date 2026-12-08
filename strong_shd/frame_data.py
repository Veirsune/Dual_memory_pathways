"""Read the official SHD HDF5 in its original order, with maximum channel pooling."""
import h5py
import numpy as np
from .encode_events import encode_events

def frames(path):
    with h5py.File(path) as source:
        labels = source['labels'][:].astype(np.int64)
        frames = np.empty((len(labels), 100, 140), dtype=np.float32)
        for i in range(len(labels)):
            frames[i] = encode_events(source['spikes/times'][i], source['spikes/units'][i], 'adaptive_time')
    return frames, labels
