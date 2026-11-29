"""Run every seeded and adversarial task and persist R8 evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
from .tasks import TITLES, EDGES, generate
from .answers import answer
from .checkers import check


def fingerprint(inputs):
    digest = hashlib.sha256()
    for key,val in inputs.items():
        digest.update(key.encode())
        if isinstance(val,dict):
            digest.update(fingerprint(val).encode())
        else:
            arr = np.asarray(val)
            digest.update(repr(arr.shape).encode())
            digest.update(arr.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,default=50)
    parser.add_argument("--output",type=Path,default=Path("results/checks.json"))
    parser.add_argument("--mode",choices=("candidate","reference"),default="candidate")
    args = parser.parse_args()
    if args.seeds<1:
        parser.error("at least one seed is required")
    rows,summary = [],[]
    start = perf_counter()
    for i,title in enumerate(TITLES,1):
        batch = []
        for seed,variant in [(s,"ordinary") for s in range(args.seeds)]+list(enumerate(EDGES[i-1])):
            task = generate(i,seed,variant)
            result = check(answer(task,args.mode=="reference"),task)
            batch.append(dict(problem=f"P{i:02}",seed=seed,variant=variant,
                              fingerprint=fingerprint(task.inputs),**result))
        rows.extend(batch)
        passed = sum(r["passed"] for r in batch)
        assert len({r["fingerprint"] for r in batch})==len(batch)
        summary.append(dict(problem=f"P{i:02}",title=title,passed=passed,total=len(batch),
                            pass_rate=passed/len(batch),checks=max(len(r["invariants"]) for r in batch),
                            max_seconds=max(r["seconds"] for r in batch)))
    out = args.output
    out.parent.mkdir(exist_ok=True,parents=True)
    report = dict(python=platform.python_version(),numpy=np.__version__,mode=args.mode,
                  seconds=perf_counter()-start,summary=summary,instances=rows)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    with out.with_suffix(".csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    passed = sum(r["passed"] for r in rows)
    print(f"{passed}/{len(rows)} passed in {report['seconds']:.3f}s")
    for r in rows:
        if not r["passed"]:
            print(r["problem"],r["seed"],r["variant"],[v for v in r["invariants"] if not v["passed"]])
    raise SystemExit(passed!=len(rows))


if __name__=="__main__":
    main()

