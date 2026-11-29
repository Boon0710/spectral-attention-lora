"""Fixed token and position features, with seeded disjoint pair splits."""
import numpy as np


def samples(seed, q=5, d=24):
    ids = np.random.default_rng(seed).permutation(q*q)
    a,b = np.divmod(ids,q)
    x = np.zeros((len(ids),3,d))
    rows = np.arange(len(ids))
    x[rows,0,a] = x[rows,1,b] = x[:,2,q] = 1
    x[:,np.arange(3),q+1+np.arange(3)] = 1
    splits = dict(train=slice(None, len(ids)-8), val=slice(-8,-4), test=slice(-4,None))
    return x, (a+b)%q, (a+2*b)%q, splits, ids

