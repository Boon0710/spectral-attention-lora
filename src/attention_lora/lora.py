"""Adapters use column-oriented A and B with a row-oriented base."""
def merged(w, a, b, c):
    return w + c * (a.T @ b.T)


def project(x, w, a, b, c):
    return x @ w + c * ((x @ a.T) @ b.T)


def gradients(x, w, a, b, c, g):
    xf = x.reshape(-1, x.shape[-1])
    gf = g.reshape(-1, g.shape[-1])
    return {
        "A": c * (gf @ b).T @ xf,
        "B": c * gf.T @ (xf @ a.T),
        "X": g @ w.T + c * (g @ b) @ a,
    }


def flop_counts(din, dout, rank, repetitions):
    dense = dout * (2 * din - 1)
    adapter = rank * (2 * din - 1) + dout * (2 * rank - 1) + 2 * dout
    merge = din * dout * (2 * rank + 1)
    return dense * repetitions + merge, (dense + adapter) * repetitions, merge // adapter + 1

