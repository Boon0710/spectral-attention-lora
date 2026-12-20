"""Check the hand-typed numbers in the prose, the first run and Proposition 3.

Writes evidence/final_checks.json. Does not modify the repository.
"""
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
REPO = next(p for p in (HERE.parent / "spectral-attention-lora", HERE.parents[1]) if (p / "problemset").is_dir())
sys.path.insert(0, str(REPO))
from src.attention_lora import spectral as sp
from src.attention_lora.data import samples
from src.attention_lora.train import train

R = HERE
n = json.loads((R / "evidence/report_numbers.json").read_text())
d = json.loads((R / "evidence/discovery_probes.json").read_text())
text = re.sub(r"\s+", " ", " ".join((R / f"src/{f}.tex").read_text() for f in ("results", "discovery_log")))
out = {}


def said(phrase, value):
    out[phrase] = dict(source_value=value, in_text=phrase in text)
    print("ok     " if phrase in text else "MISSING", phrase, value)


def sci(x):
    m, p = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(p)}}}"


c, V, A, T = n["candidate"], n["by_projection"]["V"]["energy"], n["attention"], n["tuning"]
p10 = c["problems"]["P10"]["worst_gradient"][1]["measured"]
said(f"{p10 * 1e7:.2f}\\times10^{{-7}}", p10)
said(f"{c['seconds']:.1f} seconds", c["seconds"])
slowest = max(p["max_ms"] for p in c["problems"].values())
said(f"{slowest:.0f} milliseconds", slowest)
for k in "124":
    said(f"{100 * V[k][1]:.1f}\\%", V[k][1])
said(f"{100 * T['r1']['train_accuracy']['mean']:.1f}\\%", T["r1"]["train_accuracy"]["mean"])
said(f"{100 * T['r4']['test_accuracy']['mean']:.1f}\\%", T["r4"]["test_accuracy"]["mean"])
said(f"{100 * n['energy']['1']['mean']:.1f}\\%", n["energy"]["1"]["mean"])
eff = A["source"]["effective"]
said(f"between {eff[0]:.1f} and {eff[2]:.1f}", eff)
w = max((a["approx"][k]["nystrom"][2], m, k, a["approx"][k]["worst_seed_head"]) for m, a in A.items() for k in a["approx"])
print("        worst landmark case:", w)
said(f"{w[0]:.1f}", w[0])
land = d["worst_landmark"][2]
said(f"is {land['svd_error']:.2f}", land["svd_error"])
said(sci(land["block_smallest_singular_value"]), land["block_smallest_singular_value"])
q = d["p20"]
said(sci(q["solve_error"]), q["solve_error"])
said(sci(q["condition"]), q["condition"])
assert q["solve_residual"] < 1e-16 and q["gth_error"] == 0
said(f"D={q['diagonal_logit']:.1f}", q["diagonal_logit"])
a = np.exp(-q["diagonal_logit"])
said(sci(4 * a / (1 + 3 * a)), float(4 * a / (1 + 3 * a)))
for r in d["p10_margin"]:
    said(sci(r["relative_error"]), r["relative_error"])
said(sci(d["p10_margin"][0]["gradient_norm"]), d["p10_margin"][0]["gradient_norm"])

# The saved run against the first AMD64 run, kept in the git history as bd41ffb.
old = json.loads(subprocess.check_output(["git", "-C", str(REPO), "show", "bd41ffb:results/full/experiment.json"]))
new = json.load(open(REPO / "results/full/experiment.json"))


def accuracies(j):
    return [[rec["final"][s]["accuracy"] for rec in (r["source"], r["full"], *(r["lora"][k] for k in "1248"))
             for s in ("train", "val", "test")] for r in j["runs"]]


passed = [sum(i["passed"] for i in json.load(open(REPO / f"results/{f}.json"))["instances"]) for f in ("checks", "reference_checks")]
out["against_first_run"] = dict(cpu=new["cpu"], same_accuracies=accuracies(old) == accuracies(new), passed=passed)
print(out["against_first_run"])

# Proposition 3: the row structure of the dense updates, for every head and seed.
out["proposition3"] = []
for seed in (7, 19, 31):
    base = dict(np.load(REPO / f"results/full/source_{seed}.npz"))
    base.pop("pair_ids")
    x, _, target, splits, _ = samples(seed)
    full = {k: v.copy() for k, v in base.items()}
    train(full, x, target, splits, 2, 2.0, 300, tuple(full))
    for key in ("0Q", "1Q", "0V", "1V"):
        u = full[key] - base[key]
        out["proposition3"].append(dict(
            seed=seed, matrix=key, nonzero_rows=np.flatnonzero(np.abs(u).sum(1)).tolist(),
            max_difference_rows_5_8=float(np.abs(u[5] - u[8]).max()), numerical_rank=sp.rank(u)))
        print(out["proposition3"][-1])
(R / "evidence/final_checks.json").write_text(json.dumps(out, indent=1))
