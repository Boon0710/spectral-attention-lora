"""Stable row operations and independent central differences."""
import numpy as np


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def softmax_backward(p, g):
    return p * (g - (p * g).sum(axis=-1, keepdims=True))


def cross_entropy(z, y):
    shifted = z - z.max(axis=-1, keepdims=True)
    rows = np.arange(len(y))
    loss = np.mean(np.log(np.exp(shifted).sum(axis=-1)) - shifted[rows, y])
    g = softmax(z)
    g[rows, y] -= 1
    return float(loss), g / len(y)


def differences(f, x, h=1e-5):
    assert x.dtype == np.float64
    grad = np.empty_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        try:
            x[i] = old + h
            high = f()
            x[i] = old - h
            grad[i] = (high - f()) / (2 * h)
        finally:
            x[i] = old
    return grad


def gradient_error(a, b):
    norm = np.linalg.norm
    if norm(a) + norm(b) <= 1e-10:
        return float(norm(a-b)), 1e-10
    return float(norm(a-b) / (norm(a)+norm(b))), 1e-6

