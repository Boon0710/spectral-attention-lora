"""Recompute every number quoted in Sections 4 and 5 from the saved results in results/.

Writes evidence/report_numbers.json and the LaTeX fragments in src/generated/.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent.parent
REPO = next(p for p in (HERE.parent / "spectral-attention-lora", HERE.parents[1]) if (p / "problemset").is_dir())


def load(name):
    return json.loads((REPO / "results" / name).read_text(encoding="utf-8"))


out = {}
for mode, name in (("candidate", "checks.json"), ("reference", "reference_checks.json")):
    c = load(name)
    rows = {}
    for s in c["summary"]:
        mine = [r for r in c["instances"] if r["problem"] == s["problem"]]
        grad, other = [0, None], [0, None]
        for r in mine:
            for v in r["invariants"]:
                if v["tolerance"] >= .5 or v["name"].startswith("exact"):
                    continue
                slot = grad if v["name"].startswith("central") else other
                ratio = v["measured"] / v["tolerance"]
                if ratio >= slot[0]:
                    slot[:] = [ratio, dict(check=v["name"], seed=r["seed"], variant=r["variant"],
                                           measured=v["measured"], tolerance=v["tolerance"])]
        rows[s["problem"]] = dict(title=s["title"], passed=s["passed"], total=s["total"], checks=s["checks"],
                                  edge_passed=sum(r["passed"] for r in mine if r["variant"] != "ordinary"),
                                  max_ms=1e3 * s["max_seconds"], worst_gradient=grad, worst_other=other)
    out[mode] = dict(python=c["python"], numpy=c["numpy"], seconds=c["seconds"],
                     passed=sum(r["passed"] for r in c["instances"]), total=len(c["instances"]), problems=rows)

e = load("full/experiment.json")
runs = e["runs"]
out["machine"] = {k: e[k] for k in ("python", "numpy", "cpu", "steps", "heads", "width", "hidden", "classes", "eta", "c", "seconds")}
out["controls"] = e["controls"]
modes = {"source": [r["source"] for r in runs], "dense": [r["full"] for r in runs]}
modes.update({f"r{k}": [r["lora"][str(k)] for r in runs] for k in (1, 2, 4, 8)})
out["tuning"] = {}
for m, rs in modes.items():
    d = dict(trainable=rs[0]["trainable"], max_train_seconds=max(r["seconds"] for r in rs))
    for split in ("train", "val", "test"):
        for q in ("accuracy", "loss"):
            v = [r["final"][split][q] for r in rs]
            d[f"{split}_{q}"] = dict(mean=float(np.mean(v)), per_seed=v)
    out["tuning"][m] = d
out["energy"] = {}
for k in ("1", "2", "4", "8"):
    v = [w["energy"][k] for r in runs for w in r["updates"].values()]
    out["energy"][k] = dict(mean=float(np.mean(v)), min=min(v), max=max(v))
v = [w["effective_rank"] for r in runs for w in r["updates"].values()]
out["update_effective_rank"] = dict(mean=float(np.mean(v)), min=min(v), max=max(v),
                                    numerical_ranks=sorted({w["rank"] for r in runs for w in r["updates"].values()}))
out["by_projection"] = {}
for p in "QV":
    ws = [w for r in runs for key, w in r["updates"].items() if key.endswith(p)]
    out["by_projection"][p] = dict(numerical_ranks=sorted({w["rank"] for w in ws}),
        effective_rank=[min(w["effective_rank"] for w in ws), float(np.mean([w["effective_rank"] for w in ws])), max(w["effective_rank"] for w in ws)],
        second_over_first=max(w["s"][1] / w["s"][0] for w in ws),
        energy={k: [min(w["energy"][k] for w in ws), float(np.mean([w["energy"][k] for w in ws])), max(w["energy"][k] for w in ws)] for k in ("1", "2", "4", "8")})
out["attention"] = {}
for m, rs in modes.items():
    heads = [(r["seed"], i, h) for r, rec in zip(runs, rs) for i, h in enumerate(rec["spectra"])]
    eff = [h["long"]["effective_rank"] for _, _, h in heads]
    nys = {}
    for j, k in enumerate((1, 2, 4, 8)):
        a = [(h["long"]["approximations"][j], s, i) for s, i, h in heads]
        worst = max(a, key=lambda t: t[0]["nystrom_error"])
        nys[k] = dict(svd=[min(t[0]["svd_error"] for t in a), max(t[0]["svd_error"] for t in a)],
                      nystrom=[min(t[0]["nystrom_error"] for t in a), float(np.median([t[0]["nystrom_error"] for t in a])), worst[0]["nystrom_error"]],
                      worst_seed_head=worst[1:])
    out["attention"][m] = dict(ranks=sorted({h["long"]["rank"] for _, _, h in heads}), effective=[min(eff), float(np.mean(eff)), max(eff)],
                               qk=sorted({h["qk"]["rank"] for _, _, h in heads}), vo=sorted({h["vo"]["rank"] for _, _, h in heads}), approx=nys)
s7 = runs[0]["source"]["spectra"][0]["long"]["approximations"]
out["seed7_source_head0"] = [{k: a[k] for k in ("rank_budget", "svd_error", "nystrom_error")} for a in s7]
(HERE / "evidence").mkdir(exist_ok=True)
(HERE / "evidence/report_numbers.json").write_text(json.dumps(out, indent=1))

print(json.dumps({k: out[k] for k in ("machine", "energy", "update_effective_rank", "seed7_source_head0", "controls")}))
for mode in ("candidate", "reference"):
    o = out[mode]; print(mode, o["passed"], o["total"], o["seconds"])
    for p, r in o["problems"].items():
        g, w = r["worst_gradient"], r["worst_other"]
        print(p, r["passed"], r["edge_passed"], r["checks"], f"{r['max_ms']:.2f}ms grad {g[0]:.2e}", g[1] and (g[1]["check"], g[1]["seed"], g[1]["variant"]), f"other {w[0]:.2e}", w[1] and (w[1]["check"], w[1]["seed"], w[1]["variant"], w[1]["measured"]))
for m, d in out["tuning"].items():
    print(m, d["trainable"], f"{d['max_train_seconds']:.3f}s", {k: (round(v["mean"], 4), [round(x, 3) for x in v["per_seed"]]) for k, v in d.items() if isinstance(v, dict)})
print(json.dumps(out["by_projection"], indent=1))


# ---- LaTeX fragments, so that no table or plotted value is typed by hand ----
GEN = HERE / "src/generated"
GEN.mkdir(parents=True, exist_ok=True)
NOTE = "% Generated by tools/report_numbers.py from the files in results/. Do not edit.\n"


def sci(x):
    m, p = f"{x:.1e}".split("e")
    return rf"\({m}\times10^{{{int(p)}}}\)"


def pct(x):
    return f"{100 * x:.1f}"


P = out["candidate"]["problems"]
line = lambda k: f"{k} & {P[k]['passed']}/{P[k]['total']} & {P[k]['checks']} & {sci(max(P[k]['worst_gradient'][0], P[k]['worst_other'][0]))}"
(GEN / "margins.tex").write_text(NOTE + "".join(f"{line(f'P{i:02}')} & {line(f'P{i + 10:02}')} \\\\\n" for i in range(1, 11)))

T, E = out["tuning"], out["by_projection"]
rows = ""
for m, label in (("dense", "Dense"), ("r1", "LoRA, \\(r=1\\)"), ("r2", "LoRA, \\(r=2\\)"), ("r4", "LoRA, \\(r=4\\)"), ("r8", "LoRA, \\(r=8\\)")):
    d = T[m]
    en = ["--", "--"] if m == "dense" else [pct(E[p]["energy"][m[1:]][1]) for p in "QV"]
    rows += " & ".join([label, f"{d['trainable']:,}", *[pct(d[f'{s}_accuracy']['mean']) for s in ("train", "val", "test")], *en]) + " \\\\\n"
(GEN / "rank_sweep.tex").write_text(NOTE + rows)

plots = [("mark=square*,blue!70!black", r"Energy \(E(r)\) of \(\Delta W_V\)", [E["V"]["energy"][k][1] for k in ("1", "2", "4", "8")]),
         ("mark=triangle*,blue!40!cyan,dashed", r"Energy \(E(r)\) of \(\Delta W_Q\)", [E["Q"]["energy"][k][1] for k in ("1", "2", "4", "8")]),
         ("mark=*,green!45!black", "LoRA training accuracy", [T[f"r{k}"]["train_accuracy"]["mean"] for k in (1, 2, 4, 8)]),
         ("mark=diamond*,red!70!black", "LoRA test accuracy", [T[f"r{k}"]["test_accuracy"]["mean"] for k in (1, 2, 4, 8)])]
(GEN / "rank_sweep_plot.tex").write_text(NOTE + "".join(
    f"\\addplot[thick,{s}] coordinates {{" + " ".join(f"({i},{100 * v:.2f})" for i, v in enumerate(vs)) + f"}};\n\\addlegendentry{{{n}}}\n" for s, n, vs in plots))

probe = json.loads((HERE / "evidence/discovery_probes.json").read_text())["landmark"]
(GEN / "landmark.tex").write_text(NOTE + "".join(
    f"{a['rank_budget']} & {a['svd_error']:.3f} & {a['nystrom_error']:.3f} & {b['block_condition']:.0f} \\\\\n" for a, b in zip(out["seed7_source_head0"], probe)))
