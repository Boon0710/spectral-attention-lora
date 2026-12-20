# Spectral Anatomy of Attention & LoRA

Capstone project, Topic 1, Mathematics of Computing, Vietnamese-German University, Winter Semester 2026–2027.
Pham Minh Hieu, Trinh The Hao, Nguyen Dung, Doan Minh Trung.

A two-head attention model, written in NumPy with explicit gradients, learns modular addition. The same source weights are then adapted by dense tuning and by LoRA on the query and value matrices at ranks 1, 2, 4 and 8. Twenty automatically checked problems test the mathematics behind the model.

## Setup

Use Python **3.10.4**. Only the installation of NumPy needs a network connection. Run all commands from this folder.

macOS and Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
```

Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
```

## Run

This one command runs every checker on every instance (20 problems, 52 instances each) and writes `results/checks.json` and `results/checks.csv`:

```
python -m problemset.run_all --seeds 50 --output results/checks.json
```

The other commands run the unit tests, the same checkers on the reference answers, and the training experiments:

```
python -m unittest discover -s tests -v
python -m problemset.run_all --mode reference --seeds 50 --output results/reference_checks.json
python -m scripts.run_experiments --config smoke
python -m scripts.run_experiments --config full
```

Each command takes a few seconds on a laptop. On Apple Silicon, NumPy may print `RuntimeWarning: ... encountered in matmul`. In our runs all outputs stayed finite, all checks passed and the accuracies were the same as on an AMD64 machine.

## Contents

| Path | Content |
|---|---|
| `src/attention_lora/` | Attention, MLP, LoRA, optimizers and spectral tools |
| `problemset/` | [Problem statements](problemset/statements.md), instance generator, answers, checkers and runner |
| `scripts/`, `tests/` | Training experiments and unit tests |
| `results/` | Saved output of the commands above |
| [`docs/report.pdf`](docs/report.pdf) | The report, with its LaTeX source in `docs/report/` |
| [`docs/presentation.pdf`](docs/presentation.pdf) | Slides of the 15-minute presentation |
| [`docs/implementation_guide.md`](docs/implementation_guide.md) | Derivations and worked solutions of all 20 problems |
| [`docs/discovery_log.md`](docs/discovery_log.md) | Hypotheses, dead ends and insights |
| [`docs/requirements_matrix.md`](docs/requirements_matrix.md) | Where each course requirement is met |
| [`docs/defense_notes.md`](docs/defense_notes.md) | Questions for the oral defense |
| `project_requirement/` | Course guideline and the specifications given to the AI tool |

To check one problem, call `generate(problem_id, seed, variant)` from `problemset.tasks` and pass a dictionary with the fields named in the statements to `problemset.checkers.check(submission, task)`. The runner prints the name of every failing invariant.

The use of AI tools is declared in Section 6 of the report.
