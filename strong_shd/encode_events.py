"""Single-utterance SHD frame conversion for portable inference."""
import numpy as np

def encode_events(times,units,encoding='fixed14'):
    t=np.asarray(times,dtype=np.float64);u=np.asarray(units,dtype=np.int64)
    if t.ndim!=1 or u.ndim!=1 or len(t)!=len(u) or len(t)==0:raise ValueError('Expected nonempty 1D times/units of equal length')
    if not np.isfinite(t).all() or (u<0).any() or (u>=700).any():raise ValueError('Finite times and unit indices0..699 required')
    if (np.diff(t)<0).any():order=np.argsort(t,kind='stable');t=t[order];u=u[order]
    if encoding=='fixed14':
        take=(t>=0)&(t<1.4);t=t[take];u=u[take];bins=np.floor(t/1.4*100).astype(np.int64)
    elif encoding=='adaptive_time':bins=np.minimum(((t-t[0])/(t[-1]-t[0])*100).astype(np.int64),99) if t[-1]>t[0] else np.zeros(len(t),dtype=np.int64)
    elif encoding=='equal_events':
        width=len(t)//100;bins=np.minimum(np.arange(len(t))//width,99) if width else np.full(len(t),99,dtype=np.int64)
    else:raise ValueError(encoding)
    count=np.bincount(bins*700+u,minlength=70000).reshape(100,140,5).max(2)
    if count.max()>65535:raise ValueError('Frame count exceeds uint16 capacity')
    return count.astype(np.uint16)
