# Spectral Anatomy of Attention & LoRA

A float64 NumPy capstone for Topic 1. A two-head model learns seeded modular addition, then the same source weights initialize dense target tuning and query/value LoRA at ranks 1, 2, 4 and 8. Twenty mathematical problems probe the system independently of held-out model performance.

## Run from the workspace root

Use Python **3.10.4**. The checks and experiments execute offline after the pinned dependency is installed. PowerShell commands follow.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m problemset.run_all --seeds 50 --output results/checks.json
.\.venv\Scripts\python.exe -m problemset.run_all --mode reference --seeds 50 --output results/reference_checks.json
.\.venv\Scripts\python.exe -m scripts.run_experiments --config smoke
.\.venv\Scripts\python.exe -m scripts.run_experiments --config full
```

On Unix use `.venv/bin/python` and start the venv with a Python 3.10.4 interpreter. The experiment outputs include source checkpoints, per-split learning histories, per-head spectra, approximation timings and rank controls. CPU timings depend on the host.

- [Implementation guide and all 20 worked solutions](docs/implementation_guide.md)
- [Student problem statements](problemset/statements.md)
- [Report](docs/report.pdf) and [editable source](docs/report.md)
- [15-minute slides](docs/presentation.pdf), [speaker notes](docs/presentation.md) and [defense notes](docs/defense_notes.md)
- [PDF compliance audit](docs/requirements_matrix.md) and [discovery log](docs/discovery_log.md)
- [Checker summary](results/checks.csv), [full experiment results](results/full/experiment.json) and [rank comparison](results/full/rank_sweep.svg)

For an individual problem, use `generate(problem_id, seed, variant)` from `problemset.tasks`. Submit a dictionary using the named fields in the statements to `problemset.checkers.check(submission, task)`. The runner prints failing invariant names and preserves individual residuals in JSON. For a derivative discrepancy, inspect the affected tensor and whether the check used a relative or absolute criterion.

