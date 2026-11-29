"""Single-head batched attention with explicit reverse derivative."""
import numpy as np
from .ops import softmax, softmax_backward
from . import lora


def head(x, weights, adapters=None, merge=False):
    assert x.ndim == 3 and all(w.ndim == 2 and w.shape[0] == x.shape[-1] for w in weights)
    assert weights[0].shape == weights[1].shape
    projections = []
    for name, w in zip("QKV", weights):
        if adapters and name in adapters:
            a, b, c = adapters[name]
            value = x @ lora.merged(w, a, b, c) if merge else lora.project(x, w, a, b, c)
        else:
            value = x @ w
        projections.append(value)
    q, k, v = projections
    s = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    p = softmax(s)
    return p @ v, (q, k, v, s, p)


def backward(x, weights, cache, g, adapters=None):
    q, k, v, _, p = cache
    ds = softmax_backward(p, g @ v.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    projection_grads = (ds @ k, ds.swapaxes(-1, -2) @ q, p.swapaxes(-1, -2) @ g)
    dx = np.zeros_like(x)
    grads = {}
    xf = x.reshape(-1, x.shape[-1])
    for name, w, dp in zip("QKV", weights, projection_grads):
        grads[name] = xf.T @ dp.reshape(-1, dp.shape[-1])
        if adapters and name in adapters:
            result = lora.gradients(x, w, *adapters[name], dp)
            dx += result.pop("X")
            grads.update({name + key: value for key, value in result.items()})
        else:
            dx += dp @ w.T
    return dx, grads

