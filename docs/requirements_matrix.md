# Audit against assignment PDF Sections 1–4

| PDF item | Evidence |
|---|---|
| Section 1 numerical stack | Existing local virtual environment verified as CPython 3.10.4. NumPy 2.2.6 is the sole numerical dependency. Python standard library handles CLI and reporting. |
| Section 1 derivatives | `ops.py`, `attention.py`, `model.py`, `lora.py`. All tiny-model tensors and inputs checked in candidate P04, P06, P08, P09, P10, P12 and tests. Maximum relative error 5.58×10⁻⁷. |
| Section 1 budgets | `train.py` checks elapsed wall time before every bounded step. Checker records elapsed wall time and fails over 10 s. In the saved run every training took less than 0.1 s and the slowest graded case took 0.011 s. |
| Section 1 data and exact case | Offline seeded ordered modular pairs. P11 and P19 compare a closed-form zero-factor case and a known-rank teacher. |
| R1 | `problemset/statements.md` gives return keys and tolerances. `answers.py` contains the references. |
| R2–R3 | `problemset.checkers.check(submission,task)` dispatches by problem ID, returning pass, score and named invariant residuals. At least two mathematical invariants per problem. |
| R4–R5 | `tasks.py` specifies 40 adversarial cases and generators for 1,000 ordinary seed/input combinations. The runner verifies 52 distinct input fingerprints within each problem. |
| R6 | `docs/implementation_guide.md` includes 20 worked solutions with rules and examples. |
| R7 | `docs/discovery_log.md` records the scaling counterexample, observed numerical failures, rank-sweep findings and the Markov/POD connections. |
| R8 | `python -m problemset.run_all --seeds 50 --output results/checks.json`. Both candidate and reference sweeps achieved 1,040/1,040. |
| Section 2 deliverables | Code, report (15 pages plus references), 15-minute presentation and defense notes. Section 6 of the report lists the individual contributions. |
| Section 3 scope | Topic 1 only. The contribution table and the AI-use statement are in Section 6 of the report. |
| Section 4 artefact | Configurable unmasked 1–4 head attention and MLP. Dense and Q/V LoRA reuse a source checkpoint. The full rank sweep uses three seeds. |
| Bilinear rank | P01 tests WQ WKᵀ, score multiplication and rank bound, including dₖ=1. |
| Full rank after softmax | P02 tests the Vandermonde example, rank and log-odds constraint. |
| LoRA gradients | P12 and P10 central-difference tests. The nonunit-c missing factor mutant is rejected. |
| B=0 initialization | P11 checks equality to base output, zero A gradient and the exact B gradient. |
| Merge and FLOPs | P13 tests the two outputs within 10⁻¹² and counts cached merge, factorized work and crossover. |
| Attention approximation | P16 and P17 verify the Eckart–Young tail and Nyström comparison. `results/full/experiment.json` includes errors and timing. |
| Intrinsic rank and teacher | P19 and full run compare energy and rank. Rank 1 teacher residual 2 versus rank 2 residual 0. |
| First SGD scaling | P14 and controls test the paired Gram identity and a counterexample. Lecturer clarification remains open. |
| Nearly one-hot probabilities | P20 verifies the near-identity spectrum, numerical rank and stationary distribution. |
| Product spectra and effective rank | P18 verifies WV Oₕ. P16 checks entropy rank. Source and adapted spectra are persisted by seed and head. |

The 24-problem blueprint was consolidated by combining original P01+P02 into P01, P05+P07 into P04, P13+P15 into P11, and P19+P20 into P16. All other concepts retain dedicated problems. The PDF and supplementary scope govern that consolidation.

