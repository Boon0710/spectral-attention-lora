"""Numerical rank, entropy rank, energy and attention approximations."""
import numpy as np


def rank(m):
    s = np.linalg.svd(m, compute_uv=False)
    return int(np.count_nonzero(s > max(m.shape) * np.finfo(float).eps * s[0])) if s.size else 0


def effective_rank(s):
    s = s[s > 0]
    if not s.size:
        return 0.0
    p = (s / s.max()) / (s / s.max()).sum()
    return float(np.exp(-p @ np.log(p)))


def energy(s, r):
    if not s.size or s[0] == 0:
        return None
    scaled = s / s[0]
    return float(np.sum(scaled[:r]**2) / np.sum(scaled**2))


def truncate(m,k):
    u,s,vt = np.linalg.svd(m, full_matrices=False)
    return (u[:,:k] * s[:k]) @ vt[:k], float(np.linalg.norm(s[k:]))


def nystrom(p, indices):
    block = p[np.ix_(indices,indices)]
    return p[:,indices] @ np.linalg.pinv(block, rcond=1e-12) @ p[indices,:]


def teacher(delta, r, c):
    u,s,vt = np.linalg.svd(delta, full_matrices=False)
    k = min(r,len(s))
    a = np.zeros((r,delta.shape[1]))
    b = np.zeros((delta.shape[0],r))
    a[:k] = vt[:k]
    b[:,:k] = u[:,:k] * (s[:k] / c)
    return a,b

