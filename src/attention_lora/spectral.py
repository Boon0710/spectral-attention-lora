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


def stationary(p):
    """Stationary row vector of an irreducible stochastic matrix.

    Grassmann-Taksar-Heyman elimination removes one state at a time. It only adds,
    multiplies and divides nonnegative numbers, so no digits cancel, even when P is
    close to the identity and solving pi(P - I) = 0 directly is ill-conditioned.
    """
    a = p.copy()
    for k in range(len(a)-1,0,-1):
        a[:k,k] /= a[k,:k].sum()
        a[:k,:k] += np.outer(a[:k,k],a[k,:k])
    pi = np.ones(len(a))
    for k in range(1,len(a)):
        pi[k] = pi[:k] @ a[:k,k]
    return pi/pi.sum()


def teacher(delta, r, c):
    u,s,vt = np.linalg.svd(delta, full_matrices=False)
    k = min(r,len(s))
    a = np.zeros((r,delta.shape[1]))
    b = np.zeros((delta.shape[0],r))
    a[:k] = vt[:k]
    b[:,:k] = u[:,:k] * (s[:k] / c)
    return a,b

