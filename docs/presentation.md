# Spectral Anatomy of Attention & LoRA
## 15-minute presentation

### 1 · Why rank matters (0:00–1:00)

**Show** three matrices WQ WKᵀ, P and ΔW.  
**Say** that width constrains logits, nonlinear normalization can change rank, and LoRA constrains an update. Our experiment asks how these facts relate in a small learnable system.

### 2 · Trace one example (1:00–3:00)

**Show** input (3,4,query) → two attention heads → residual MLP → five logits. Width 24, head width 12, three positions. The source class is 2 and the target class is 1. Explain feature positions and why the final query can read both operands. For S=[[0,0],[0,1]] and values (2,6), work out the output 4 and 4.924.

### 3 · Defend manual differentiation (3:00–5:30)

Derive J=diag(p)−ppᵀ by the quotient rule. Multiply it by upstream and show that its sum vanishes. Apply the product rule to C and S and explain that the input has a residual derivative plus three paths per head. Show the central-difference formula and measured maximum 5.58×10⁻⁷. Explain the exact-zero absolute criterion.

### 4 · Explain both rank statements (5:30–7:00)

Show the rank-one score matrix from slide 2 and det P=(e−1)/(2(1+e)). Then show why log-odds differences still factor through the narrow score map. Relate this to the head-width result in Bhojanapalli et al. [ICML paper](https://proceedings.mlr.press/v119/bhojanapalli20a.html)

### 5 · Explain LoRA and the first step (7:00–9:30)

Show W=W₀+cBA. Differentiate the two factor paths. At B=0 underline gA=0 and gB=cGAᵀ. Derive ΔW₁=−ηc²GAᵀA. Use the three scalar outputs −.1, −.1, −.2 to explain the Gram assumption. Contrast the finite-difference rejection of the missing-c mutant with the valid case.

### 6 · Compare what the data say (9:30–12:00)

Show the rank sweep table in the report. Rank four captures about 98.8% of dense update energy and fits the training pairs. Held-out evaluation is only four pairs per seed, and mean LoRA test accuracy is 8.3% at every tested rank. Show one 16-token approximation comparison. Explain why SVD has the optimal error and why a pseudoinverse still allows amplification. Show residual 2 versus 0 for the exact teacher.

### 7 · Demonstrate checker and cross-domain result (12:00–14:00)

Run the R8 command or open its saved CSV. Show one passing and one deliberately wrong submission from `test_targeted_mutants`. Explain how nearly identity P can be full rank while the Markov stationary solve becomes ill-conditioned. The symmetry argument supplies the uniform answer even where the residual alone is misleading.

### 8 · Close with limits (14:00–15:00)

State the evidence for correct implementation and the limits of the experiment. The dense and LoRA parameter spaces differ, the held-out estimate is coarse, and the scaling anchor requires an initialization condition. Open individual questions with the shape and gradient reference from the defense notes.

