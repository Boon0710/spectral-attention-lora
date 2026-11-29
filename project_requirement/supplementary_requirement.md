# Supplementary Requirements — Strict Assignment Compliance

These requirements supplement `Project1_Codex_Prompt.md` and `Project1_Learning_Guide.md`.

The objective is to satisfy all explicit requirements in `Capstone_Project_Topics.pdf`, particularly Sections 1–4, while minimizing unnecessary implementation complexity and workload.

Do not introduce optional features, additional experiments, algorithms or engineering infrastructure unless they are necessary to satisfy an explicit assignment requirement.

## 1. Training and experimental scope

Implement only the training modes necessary for Topic 1:

- Full fine-tuning.
- LoRA fine-tuning of WQ and WV.

Both modes should start from the same initial checkpoint to allow meaningful comparison.

Use only one synthetic task: modular addition, as specified in the original implementation prompt. Choose a small configuration that can be trained within the required CPU time limit.

Investigate different LoRA ranks to compare their performance against the captured singular-value energy of the full fine-tuning weight updates.

Do not implement additional training baselines, synthetic tasks or large-scale experiments.

## 2. Required spectral analysis

Implement and verify the spectral analysis explicitly specified in Topic 1:

- SVD of WQ WKᵀ.
- SVD of WV WO.
- SVD of the full fine-tuning update ΔW.
- Effective rank.
- Low-rank approximation of the attention matrix P.
- Best rank-k approximation error using the Eckart–Young theorem.
- Comparison with a Nyström-style approximation.
- Captured singular-value energy fraction compared with LoRA rank.

Only one alternative approximation method is necessary because the assignment specifies Nyström **or** Linformer-style projections.

Do not introduce additional spectral metrics or approximation methods beyond what is needed to satisfy these requirements.

## 3. Required Topic 1 edge cases

Ensure that all four edge cases explicitly listed in Topic 1 are implemented and automatically verified:

### 3.1. Rank-one attention logits

Use dk = 1 and verify that the attention logits have rank at most one.

### 3.2. Nearly one-hot attention

Construct nearly one-hot attention probabilities and investigate their degenerate spectral behavior.

Correctly distinguish mathematical rank, numerical rank and the singular-value spectrum.

### 3.3. Sufficient LoRA rank

Construct an exactly solvable case where r ≥ rank(ΔW*) and verify that LoRA can represent the full target weight update.

Distinguish exact representability from guaranteed convergence during training.

### 3.4. Missing α/r scaling factor

Construct a deliberately incorrect LoRA gradient that omits the α/r factor.

Verify that the automatic checker detects this incorrect gradient.

In addition to these four topic-specific cases, ensure that every problem satisfies R4: at least two adversarial variants, including at least one degenerate, ill-conditioned or reasoning-breaking case.

Do not introduce additional edge cases beyond those necessary to satisfy the assignment.

## 4. α/r scaling investigation

Retain the α/r scaling anchor from Topic 1.

The assignment states that changing r while keeping α/r fixed leaves the magnitude of the first update unchanged.

However, this statement requires additional mathematical assumptions.

For the first SGD step with B = 0, derive:

ΔW₁ = −η(α/r)² G AᵀA,

where G is the gradient with respect to the effective weight.

Explain the dependence on AᵀA and provide:

- A controlled example where the stated invariance holds.
- A counterexample demonstrating why it does not hold universally.
- An automatic checker verifying the correct mathematical relationship.

Clearly document this qualification and identify it as a point requiring clarification from the lecturer.

Do not introduce an extensive initialization or optimizer comparison study.

## 5. Common requirements R1–R8

Ensure that the existing proposed problem set satisfies every common requirement without introducing unnecessary infrastructure.

**R1 — Machine-checkable answers**

Every problem must have a closed-form or numerical answer with a stated tolerance. No manual grading.

**R2 — Automatic checker**

Every problem must provide a function `check(submission, task)` returning pass/fail, a score in [0, 1] and per-invariant results.

**R3 — Invariants**

Every problem must declare at least two testable mathematical identities or inequalities.

**R4 — Edge cases**

Every problem must include at least two adversarial variants, with at least one degenerate, ill-conditioned or reasoning-breaking case.

**R5 — Instance generator**

Every problem must support at least 50 generated instances with the same solution structure.

**R6 — Worked solutions**

Every problem must have a step-by-step reference solution, with each step naming the mathematical fact or rule that justifies it.

**R7 — Discovery log**

Maintain a genuine record of hypotheses, experiments, dead ends and insights. Include at least one cross-domain connection.

**R8 — Reproducibility**

Provide one command that executes every checker on every instance and writes a results file.

The assignment requires at least 20 problems. The original proposed set contains 24 problems. Do not expand the problem set beyond these 24.

If the workload becomes excessive, the problem set may be reduced to 20 problems, provided that all eight Topic 1 anchor problems and all common requirements remain fully covered.

## 6. Ground rules

Strictly enforce the original assignment constraints:

- NumPy/SciPy only for numerical computation.
- No automatic differentiation libraries.
- Every gradient must be derived and implemented manually.
- Verify gradients using central finite differences in float64, with relative error strictly below 10⁻⁶.
- Each full training run must take at most 30 minutes on CPU.
- Each checker must take at most 10 seconds.
- No network dependency during project execution.
- Data must be generated from a seed or bundled with the submission under 5 MB.
- Include exactly solvable cases with known correct answers and automatic verification.

A decreasing training loss alone must not be treated as evidence of mathematical correctness.

## 7. Cross-domain connection

Satisfy R7 using the cross-domain connections suggested in Topic 1:

- Attention matrices as row-stochastic matrices, connected to Markov chains and Perron–Frobenius theory.
- Singular-value decomposition of weight updates, connected to proper orthogonal decomposition (POD) in mechanics.

The assignment requires at least one cross-domain connection. A mathematically justified explanation of one connection is sufficient.

Do not implement a separate Markov-chain simulation or mechanical simulation.

## 8. Milestones and final deliverables

Follow the milestones specified in the assignment:

- Week 7 — Kickoff: topic, group and one-page proposal.
- Week 9 — M1: core artefact and five problems with working checkers.
- Week 11 — M2: 15 problems and instance generator.
- Week 14 — Freeze: at least 20 problems, passing checkers and draft discovery log.
- Week 15 — Final: report, presentation and individual questioning.

Prepare the required deliverables:

1. Code repository containing the working artefact and problem set.
2. Report of 10–15 pages.
3. Presentation suitable for 15 minutes.
4. Preparation materials for individual questioning.

Follow the original report structure:

1. Motivation and link to the syllabus (1–2 pages).
2. Mathematical background with proofs or proof sketches (2–3 pages).
3. Problem-set design, invariants, edge-case rationale and generator (3–4 pages).
4. Results, pass rates, difficulty spread and example worked solutions (2–3 pages).
5. Discovery log (1–2 pages).
6. Individual contributions (0.5 page).

Do not fabricate individual contributions, experimental results or completed milestones.

## 9. Educational implementation documentation

This section is an additional requirement from the student, rather than from the assignment.

Create a detailed `docs/implementation_guide.md` explaining the actual implemented system.

For each major component, explain:

- The mathematical foundations.
- Why the component is necessary.
- Step-by-step mathematical derivations.
- The logic behind the algorithm.
- Matrix and tensor dimensions.
- Small worked numerical examples.
- How the mathematical formulas translate into NumPy code.
- How the implementation is mathematically verified.

Cover the self-attention forward pass, manual backpropagation, MLP, loss function, LoRA, gradient checking, spectral analysis, instance generators and automatic checkers.

Explain all implemented problems and their worked solutions.

Assume that the student has a computer science background and foundational knowledge of calculus and linear algebra but is still learning deep learning, attention and LoRA.

Use clear, accessible language without sacrificing mathematical rigor.

The documentation must correspond to the actual source code, not merely the proposed architecture.

## 10. Final verification and scope control

Before declaring completion, compare the implemented project directly against Sections 1–4 of `Capstone_Project_Topics.pdf`.

Verify all ground rules, common requirements R1–R8, Topic 1 anchor problems, required edge cases and final deliverables.

Execute the required gradient checks, automatic checkers, generated instances and training experiments.

Report actual results and clearly identify any failed or unverified requirements.

Prioritize the following, in order:

1. Mathematical correctness.
2. Complete coverage of the assignment requirements.
3. Automatic mathematical verification.
4. Reproducibility.
5. Code readability.
6. Educational explanations.

Do not expand the project beyond the necessary scope. Choose the simplest implementation that correctly satisfies each requirement.

This supplementary specification overrides any optional enhancements suggested elsewhere in the implementation prompt or learning guide.