"""Full-batch training bounded by iterations and wall time."""
from time import perf_counter
import numpy as np
from .model import forward, loss_and_grad
from .ops import cross_entropy
from .optim import Adam


def evaluate(p,x,y,splits,heads,c):
    result = {}
    for name, idx in splits.items():
        z,_ = forward(p,x[idx],heads,c)
        result[name] = dict(loss=cross_entropy(z,y[idx])[0],
                            accuracy=float(np.mean(z.argmax(axis=-1)==y[idx])))
    return result


def train(p,x,y,splits,heads,c,steps,keys,eta=.015):
    start = perf_counter()
    opt = Adam(p,keys)
    idx = splits["train"]
    initial = evaluate(p,x,y,splits,heads,c)
    history = [{"step":0,**initial}]
    for step in range(1,steps+1):
        if perf_counter()-start > 1799:
            raise TimeoutError("CPU training budget exceeded")
        _,g,_ = loss_and_grad(p,x[idx],y[idx],heads,c)
        opt.step(p,g,eta)
        if step % 50 == 0 or step == steps:
            history.append({"step":step,**evaluate(p,x,y,splits,heads,c)})
    return dict(initial=initial, final=history[-1], history=history, seconds=perf_counter()-start,
                trainable=sum(p[k].size for k in keys), stored=sum(v.size for v in p.values()))

