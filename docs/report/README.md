# Capstone report: LaTeX source

Build with Docker: `sh build.sh` writes `main.pdf`; the log is `build/main.log`. The template needs TeX Live with biber.

- `main.tex` sets the order; the sections are in `src/`. `\backgroundversion` selects the short (submitted) or the full version of Section 2.
- `researchdiary_png.sty` is the lecturer's template; changed lines are marked `% VGU:`.
- `tools/` recomputes the reported numbers from `results/`. Run with the repository's Python: `discovery_probes.py`, then `report_numbers.py`, then `final_checks.py`. They write `evidence/` and the table rows in `src/generated/`.
