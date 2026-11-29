"""Residual self-attention and tokenwise MLP with a query classifier."""
import numpy as np
from . import attention
from .ops import cross_entropy


def initialize(d, heads, hidden, classes, seed):
    if not 1 <= heads <= 4 or d % heads:
        raise ValueError("heads must be in 1–4 and divide width")
    rng = np.random.default_rng(seed)

    def weight(a, b):
        return rng.normal(0, 1 / np.sqrt(a), (a, b))

    p = {f"{i}{name}": weight(d, d // heads) for i in range(heads) for name in "QKV"}
    return dict(p, O=weight(d,d), W1=weight(d,hidden), W2=weight(hidden,d),
                b1=np.zeros(hidden), b2=np.zeros(d), Wc=weight(d,classes), bc=np.zeros(classes))


def with_adapters(base, heads, rank, seed):
    p = {k: v.copy() for k, v in base.items()}
    rng = np.random.default_rng(seed)
    for i in range(heads):
        for name in "QV":
            key = f"{i}{name}"
            din, dout = p[key].shape
            p[key+"A"] = rng.normal(0, 1/np.sqrt(din), (rank,din))
            p[key+"B"] = np.zeros((dout,rank))
    return p


def head_parameters(p, i, c):
    weights = [p[f"{i}{name}"] for name in "QKV"]
    adapters = {name: (p[f"{i}{name}A"], p[f"{i}{name}B"], c)
                for name in "QV" if f"{i}{name}A" in p}
    return weights, adapters


def mlp(u, p):
    f = np.tanh(u @ p["W1"] + p["b1"])
    return u + f @ p["W2"] + p["b2"], f


def mlp_backward(u, f, p, g):
    dz = (g @ p["W2"].T) * (1 - f*f)
    gf, df = g.reshape(-1,g.shape[-1]), dz.reshape(-1,dz.shape[-1])
    grads = dict(W1=u.reshape(-1,u.shape[-1]).T @ df, b1=df.sum(axis=0),
                 W2=f.reshape(-1,f.shape[-1]).T @ gf, b2=gf.sum(axis=0))
    return g + dz @ p["W1"].T, grads


def forward(p, x, heads, c=1.0, merge=False):
    outputs = [attention.head(x, *head_parameters(p,i,c), merge=merge) for i in range(heads)]
    cat = np.concatenate([v for v,_ in outputs], axis=-1)
    u = x + cat @ p["O"]
    r, f = mlp(u, p)
    z = r[:, -1] @ p["Wc"] + p["bc"]
    return z, (cat, u, r, f, [cache for _,cache in outputs])


def loss_and_grad(p, x, y, heads, c=1.0):
    z, (cat, u, r, f, caches) = forward(p, x, heads, c)
    loss, gz = cross_entropy(z, y)
    dr = np.zeros_like(r)
    dr[:, -1] = gz @ p["Wc"].T
    du, grads = mlp_backward(u, f, p, dr)
    grads.update(Wc=r[:,-1].T @ gz, bc=gz.sum(axis=0),
                 O=cat.reshape(-1,cat.shape[-1]).T @ du.reshape(-1,du.shape[-1]))
    dx = du.copy()
    for i, dc in enumerate(np.split(du @ p["O"].T, heads, axis=-1)):
        w, adapters = head_parameters(p, i, c)
        dxi, gi = attention.backward(x,w,caches[i],dc,adapters)
        dx += dxi
        grads.update({f"{i}{key}": value for key,value in gi.items()})
    return loss, grads, dx

