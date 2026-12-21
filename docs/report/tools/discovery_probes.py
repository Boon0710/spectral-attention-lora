"""Reproduce the numerical episodes told in the discovery log.

Does not modify the repository. Writes evidence/discovery_probes.json.
"""
import json, platform, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
REPO = next(p for p in (HERE.parent / "spectral-attention-lora", HERE.parents[1]) if (p / "problemset").is_dir())
sys.path.insert(0, str(REPO))
from problemset.tasks import generate
from problemset.answers import answer
from src.attention_lora import ops, spectral as sp, model
from src.attention_lora.data import samples

out = dict(python=platform.python_version(), numpy=np.__version__, machine=platform.machine())


# 1. P20: a tiny residual with a wrong stationary vector.
t = generate(20, 1, "nearly_identity")
p = ops.softmax(t.inputs["Z"]); n = len(p)
m = p.T - np.eye(n); m[-1] = 1
pi = np.linalg.solve(m, np.r_[np.zeros(n - 1), 1.])
g = sp.stationary(p)
out["p20"] = dict(size=n, diagonal_logit=float(t.inputs["Z"][0, 0]), condition=float(np.linalg.cond(m)),
                  solve_error=float(np.max(np.abs(pi - 1 / n))), solve_residual=float(np.max(np.abs(pi @ p - pi))),
                  gth_error=float(np.max(np.abs(g - 1 / n))), gth_residual=float(np.max(np.abs(g @ p - g))))
worst = 0
for seed in range(50):
    t = generate(20, seed); p = ops.softmax(t.inputs["Z"])
    worst = max(worst, float(np.max(np.abs(sp.stationary(p) - answer(t, True)["pi"]))))
out["p20"]["gth_worst_error_50_ordinary"] = worst

# 2. P14 reference order: numerical rank of a product whose exact rank is at most r.
t = generate(14, 15); d = t.inputs; a = d["A"]
for name, u in (("G(A'A)", -d["eta"] * d["C"]**2 * (d["G"] @ (a.T @ a))), ("(GA')A", -d["eta"] * d["C"]**2 * ((d["G"] @ a.T) @ a))):
    out.setdefault("p14", {})[name] = dict(r=len(a), shape=u.shape, s=np.linalg.svd(u, compute_uv=False).tolist(), numerical_rank=sp.rank(u))

# 3. Landmark approximation: conditioning of the landmark block for the saved seed-7 source model.
base = dict(np.load(REPO / "results/full/source_7.npz"))
from src.attention_lora.attention import head
long_x = np.random.default_rng(7 + 492).normal(0, .4, (1, 16, 24))
w, _ = model.head_parameters(base, 0, 2.0)
att = head(long_x, w)[1][-1][0]
out["landmark"] = []
for k in (1, 2, 4, 8):
    b = att[:k, :k]
    s = np.linalg.svd(b, compute_uv=False)
    out["landmark"].append(dict(k=k, block_smallest_singular_value=float(s[-1]), block_condition=float(s[0] / s[-1]),
                                svd_error=sp.truncate(att, k)[1], nystrom_error=float(np.linalg.norm(att - sp.nystrom(att, np.arange(k))))))

# 4. Why the query update has rank one: the gradient of WQ has one nonzero token row.
x, y, target, splits, ids = samples(7)
_, grads, _ = model.loss_and_grad(base, x[splits["train"]], target[splits["train"]], 2)
out["gradient_rank"] = {k: dict(rank=sp.rank(grads[k]), nonzero_rows=np.flatnonzero(np.abs(grads[k]).sum(1) > 0).tolist()) for k in ("0Q", "0V", "1Q", "1V")}
out["gradient_rank"]["rows_5_and_8_identical_in_Q"] = bool(np.allclose(grads["0Q"][5], grads["0Q"][8], rtol=1e-12, atol=0))

# 5. P10: why the largest relative gradient error sits on one small tensor.
t = generate(10, 39); d = t.inputs
_, g, _ = model.loss_and_grad(d["P"], d["X"], d["Y"], d["H"], d["C"])
from problemset.answers import oracle_model
out["p10_margin"] = []
for h in (1e-4, 1e-5, 1e-6):
    num = ops.differences(lambda: oracle_model(d["P"], d["X"], d["Y"], d["H"], d["C"]), d["P"]["0QA"], h)
    out["p10_margin"].append(dict(h=h, gradient_norm=float(np.linalg.norm(g["0QA"])), absolute_error=float(np.linalg.norm(g["0QA"] - num)),
                                  relative_error=ops.gradient_error(g["0QA"], num)[0]))

# 6. The largest landmark error in the saved runs: rank-1 LoRA, seed 19, head 0, k = 4.
from src.attention_lora.train import train
base = dict(np.load(REPO / "results/full/source_19.npz"))
base.pop("pair_ids")
x, y, target, splits, ids = samples(19)
p = model.with_adapters(base, 2, 1, 19 + 715)
train(p, x, target, splits, 2, 2.0, 300, tuple(k for k in p if k not in base))
from src.attention_lora import lora
w, ad = model.head_parameters(p, 0, 2.0)
w = [lora.merged(b, *ad[n]) if n in ad else b for n, b in zip("QKV", w)]
att = head(np.random.default_rng(19 + 492).normal(0, .4, (1, 16, 24)), w)[1][-1][0]
out["worst_landmark"] = []
for k in (1, 2, 4, 8):
    s = np.linalg.svd(att[:k, :k], compute_uv=False)
    out["worst_landmark"].append(dict(k=k, block_smallest_singular_value=float(s[-1]), block_condition=float(s[0] / s[-1]),
                                      svd_error=sp.truncate(att, k)[1], nystrom_error=float(np.linalg.norm(att - sp.nystrom(att, np.arange(k))))))
(HERE / "evidence/discovery_probes.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
