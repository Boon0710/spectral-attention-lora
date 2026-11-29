"""Reproduce the source checkpoint, target runs and spectral comparisons."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
from src.attention_lora import model, spectral as sp, lora
from src.attention_lora.data import samples
from src.attention_lora.train import train
from src.attention_lora.attention import head


def spectrum(matrix):
    s = np.linalg.svd(matrix,compute_uv=False)
    return dict(s=s.tolist(),rank=sp.rank(matrix),effective_rank=sp.effective_rank(s))


def inspect(p,h,c,x,long_x):
    records = []
    for i in range(h):
        w, adapters = model.head_parameters(p,i,c)
        q,k,v = [lora.merged(base,*adapters[name]) if name in adapters else base
                 for name,base in zip("QKV",w)]
        width = v.shape[1]
        record = dict(qk=spectrum(q@k.T),vo=spectrum(v@p["O"][i*width:(i+1)*width]))
        for label,features in (("sample",x),("long",long_x)):
            _,cache = head(features,(q,k,v))
            a = cache[-1][0]
            comparisons = []
            for r in (1,2,4,8):
                start = perf_counter()
                approximation,tail = sp.truncate(a,r)
                svd_time = perf_counter()-start
                start = perf_counter()
                n = sp.nystrom(a,np.arange(min(r,len(a))))
                nys_time = perf_counter()-start
                comparisons.append(dict(rank_budget=min(r,len(a)),svd_tail=tail,
                    svd_error=float(np.linalg.norm(a-approximation)),
                    nystrom_error=float(np.linalg.norm(a-n)),svd_seconds=svd_time,nystrom_seconds=nys_time))
            record[label] = {**spectrum(a),"approximations":comparisons}
        records.append(record)
    return records


def experiment(seed,steps,path):
    x,y,target,splits,ids = samples(seed)
    h,c = 2,2.0
    base = model.initialize(24,h,32,5,seed)
    source = train(base,x,y,splits,h,c,steps,tuple(base))
    np.savez(path/f"source_{seed}.npz",**base,pair_ids=ids)
    long_x = np.random.default_rng(seed+492).normal(0,.4,(1,16,24))
    test_x = x[splits["test"]][:1]
    source["spectra"] = inspect(base,h,c,test_x,long_x)
    full = {k:v.copy() for k,v in base.items()}
    dense = train(full,x,target,splits,h,c,steps,tuple(full))
    dense["spectra"] = inspect(full,h,c,test_x,long_x)
    updates = {}
    for key in ("0Q","0V","1Q","1V"):
        delta = full[key] - base[key]
        s = np.linalg.svd(delta,compute_uv=False)
        updates[key] = {**spectrum(delta),"energy":{r:sp.energy(s,r) for r in (1,2,4,8)}}
    adapters = {}
    for r in (1,2,4,8):
        p = model.with_adapters(base,h,r,seed+715)
        keys = tuple(k for k in p if k not in base)
        result = train(p,x,target,splits,h,c,steps,keys)
        assert all(np.array_equal(p[k].view(np.uint64),base[k].view(np.uint64)) for k in base)
        result["spectra"] = inspect(p,h,c,test_x,long_x)
        result["alpha"] = r*c
        adapters[r] = result
    return dict(seed=seed,ids=ids.tolist(),source=source,full=dense,lora=adapters,updates=updates)


def controls():
    g = np.array([[1.]])
    updates = []
    for a in (np.array([[1.]]),np.array([[1.],[0.]]),np.ones((2,1))):
        b = -.1*g@a.T
        updates.append(float((b@a).item()))
    delta = np.diag([4.,2.,0.])
    teacher_errors = []
    for r in (1,2):
        a,b = sp.teacher(delta,r,2)
        teacher_errors.append(float(np.linalg.norm(2*b@a-delta)))
    np.testing.assert_allclose(updates, [-.1,-.1,-.2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(teacher_errors, [2,0], rtol=0, atol=1e-12)
    return dict(first_step=updates, teacher_residuals=teacher_errors)


def plot_rank_sweep(runs,path):
    """Write the rank comparison as a dependency-free vector figure."""
    ranks = (1,2,4,8)
    curves = (
        ("Dense Q/V energy","#185a9d",[np.mean([w["energy"][r] for run in runs
                                               for w in run["updates"].values()]) for r in ranks]),
        ("LoRA train accuracy","#14724c",[np.mean([run["lora"][r]["final"]["train"]["accuracy"]
                                                  for run in runs]) for r in ranks]),
        ("LoRA test accuracy","#a93628",[np.mean([run["lora"][r]["final"]["test"]["accuracy"]
                                                 for run in runs]) for r in ranks]),
    )
    xs = [75,245,415,585]
    def y(value):
        return 290-240*value

    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="660" height="365" viewBox="0 0 660 365">',
             '<title>Dense update energy and LoRA accuracy by rank</title>',
             '<rect width="660" height="365" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#172433">',
             '<text x="25" y="25" font-size="18">Dense update energy and LoRA accuracy by rank</text>']
    for fraction in (0,.25,.5,.75,1):
        yy = y(fraction)
        lines.extend((f'<path d="M65 {yy}H610" stroke="#d5dce2"/>',
                      f'<text x="55" y="{yy+4}" text-anchor="end">{fraction:.0%}</text>'))
    for x,r in zip(xs,ranks):
        lines.append(f'<text x="{x}" y="315" text-anchor="middle">r = {r}</text>')
    for j,(label,color,values) in enumerate(curves):
        points = " ".join(f"{x},{y(value):.2f}" for x,value in zip(xs,values))
        lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x,value in zip(xs,values):
            lines.append(f'<circle cx="{x}" cy="{y(value):.2f}" r="4" fill="{color}"/>')
        lines.append(f'<text x="{28+j*207}" y="346" fill="{color}">{label}</text>')
    path.write_text("\n".join([*lines,"</g></svg>"]),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",choices=["smoke","full"],default="full")
    args = parser.parse_args()
    seeds,steps = ([7],5) if args.config=="smoke" else ([7,19,31],300)
    path = Path("results")/args.config
    path.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    runs = [experiment(seed,steps,path) for seed in seeds]
    output = dict(python=platform.python_version(), numpy=np.__version__,cpu=platform.processor(),
                  steps=steps,heads=2,width=24,hidden=32,classes=5,eta=.015,c=2,
                  runs=runs,controls=controls(),seconds=perf_counter()-start)
    (path/"experiment.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    plot_rank_sweep(runs,path/"rank_sweep.svg")
    with (path/"history.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","mode","step","split","loss","accuracy"])
        for run in runs:
            for name,record in [("source",run["source"]),("full",run["full"]),*run["lora"].items()]:
                for checkpoint in record["history"]:
                    for split in ("train","val","test"):
                        m = checkpoint[split]
                        writer.writerow([run["seed"],name,checkpoint["step"],split,m["loss"],m["accuracy"]])
    print(f"{args.config}: {output['seconds']:.3f} s")


if __name__=="__main__":
    main()

