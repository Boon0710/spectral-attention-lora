# Spectral anatomy of attention & LoRA
## A mathematical and implementation study guide

**Mathematics of Computing — Capstone Topic 1**

Source: *Capstone Project Topics*, pp. 1–4, supplied assignment. This guide expands the assignment into a proposed implementation and study plan; it is not a report of completed experiments. All formulas below use the explicitly stated convention. The companion Codex prompt instructs Codex to implement and validate the system and produce documentation matching the actual code.

## 1. What are we investigating?

The central question is whether the useful transformations in attention and task adaptation can be represented with fewer independent directions than their matrix dimensions suggest. Attention logits have a structural rank bound. Applying a nonlinear softmax changes this property. LoRA imposes another rank constraint, this time on a weight update rather than on the attention probabilities. These are three different matrices and three different claims. A successful experiment distinguishes them.

The project has two outputs: a trained NumPy model (the artefact) and a collection of mathematical exercises that can be graded automatically. A decrease in training loss is evidence of optimization, not a proof that the gradients, rank claims or implementation are correct.

### Requirements checklist

| Rule | What must be produced |
|---|---|
| R1 | Numeric or closed-form answer, declared tolerance, no manual grading |
| R2 | `check(submission, task)` returns pass/fail, score in [0,1], per-invariant outcomes |
| R3 | At least two independently testable invariants per problem |
| R4 | At least two adversarial variants per problem, including a degenerate or reasoning-breaking case |
| R5 | At least 50 distinct generated instances per problem |
| R6 | Worked reference solution naming the rule justifying every step |
| R7 | Genuine discovery log, including a cross-domain connection |
| R8 | One command runs all checkers on all instances, writes results |

Use NumPy/SciPy only for numerical work. Write every trainable gradient manually and verify by central differences in float64 with relative error < 10^-6. A full training run must be at most 30 minutes on CPU and each checker at most 10 seconds. Data must be seeded or bundled under 5 MB; execution is offline. Deliver the repository, 10–15 page report, 15-minute presentation and individual defense. Proposed 24 problems × (50 ordinary instances + 2 edge cases) = 1,248 checks minimum. These are planned checks, not observed passes.

## 2. Mathematical prerequisites

### Matrix multiplication and rank

For A of shape m×n and B of shape n×p, (AB)[i,j] = sum_k A[i,k]B[k,j]. Each column of AB is a linear combination of columns of A, so rank(AB) ≤ rank(A). Applying the same reasoning to (AB)^T = B^T A^T gives rank(AB) ≤ rank(B). Thus rank(AB) ≤ min(rank(A), rank(B)). Rank counts independent directions, not the number of nonzero entries. For example, [[1,2],[2,4]] has four nonzero entries but rank 1.

### Norms, inner products and SVD

The Frobenius norm is ||M||_F = sqrt(sum_ij M_ij²). The Frobenius inner product is <G,H> = tr(G^T H). The singular value decomposition is M = U diag(s) V^T with orthonormal columns of U,V and s_1 ≥ s_2 ≥ ... ≥ 0. Singular values are square roots of eigenvalues of M^T M. They measure stretching along orthogonal directions. Use SVD directly rather than computing M^T M, which squares the condition number. Numerical rank depends on a tolerance: by default tol = max(M.shape) × machine epsilon × s_max, counting s > tol. A zero matrix has rank 0.

```python
u, s, vt = np.linalg.svd(M, full_matrices=False)
rank = np.count_nonzero(s > max(M.shape)*np.finfo(M.dtype).eps*s[0])
Mk = (u[:, :k] * s[:k]) @ vt[:k, :]
```

Handle empty matrices and k=0 explicitly. For M=diag(4,3,1), rank is 3; best rank-1 approximation is diag(4,0,0), with Frobenius error sqrt(10); rank-2 error is 1. Total squared energy is 26; rank-2 captures 25/26. Effective rank is a continuous measure rather than an integer: let p_i=s_i/sum(s); r_eff=exp(-sum_{p_i>0} p_i log p_i). Define r_eff=0 for the zero matrix. Uniform positive singular values give r_eff equal to rank; concentrated spectra give lower values. Do not confuse this definition with stable rank ||M||_F²/||M||_2² or squared-energy entropy.

### Matrix calculus

A gradient G=dL/dM has the same shape as M. The differential identity dL=<G,dM> provides a reliable way to derive gradients. For Y=AB, dY=dA B+A dB. Therefore dL=tr(G^T dA B)+tr(G^T A dB)=<G B^T,dA>+<A^T G,dB>, using cyclic trace. Hence dA=G B^T and dB=A^T G in backprop notation. This one rule covers nearly every projection in the model. When a variable affects two paths, add the two gradient contributions.

## 3. Synthetic task and architecture

Choose modulus q=5 or 7. A sample is two integers a,b and a special query token. Source target y=(a+b) mod q; target adaptation y=(a+2b) mod q. Example with q=5, a=3,b=4: source label 2, target label 1. Encode each token with fixed one-hot features and separate positional features (otherwise a permutation-equivariant model cannot distinguish roles in the asymmetric target). Pad to width d=24 or 32. Use T=3, H=2 heads initially, dk=dv=d/H, hidden width f=32 or 64. Allow H in 1–4 with compatible dimensions. All possible pairs are small; generate seeded splits of pair IDs and avoid duplicate leakage across splits. Training on a small finite task may memorize; report held-out accuracy and training accuracy separately. A random baseline is 1/q. No claim that modular generalization is guaranteed.

### Shape convention

Use rows for tokens. The assignment's LoRA equation uses column vectors; transpose its effective weights when inserting them into the row-based model.

| Symbol | Shape | Meaning |
|---|---|---|
| X | T×d | Token/position input |
| WQ, WK | d×dk | Query/key projections per head |
| WV | d×dv | Value projection per head |
| Q,K | T×dk | Queries, keys |
| V,C | T×dv | Values, weighted contexts |
| S,P | T×T | Logits, row-normalized attention |
| Ccat | T×(H dv) | Concatenated contexts |
| WO | (H dv)×d | Output projection |
| U | T×d | Input plus attention output |
| W1,b1 | d×f, f | First MLP affine layer |
| W2,b2 | f×d, d | Second MLP affine layer |
| Wc,bc | d×q, q | Output classifier |

A batch can be implemented as a loop over samples, accumulating gradient arrays then dividing once by batch size. This makes initial code easier to audit, though batched vectorization may be faster. All equations below refer to one sample.

## 4. Self-attention: forward pass

Queries describe what each token is looking for; keys describe how a token can be matched; values carry content to aggregate. These descriptions are intuitions for learned linear maps, not fixed semantic meanings.

Q=XWQ, K=XWK, V=XWV.

S=QK^T/sqrt(dk). In entry form, S_ij = dot(Q_i,K_j)/sqrt(dk). If independent unit-variance coordinates are multiplied and summed, the variance of the unscaled dot product is dk. Dividing by sqrt(dk) keeps its variance near 1 under those assumptions, reducing softmax saturation.

P_ij = exp(S_ij)/sum_l exp(S_il). Each row is a probability distribution over keys. Subtract the row maximum before exponentiation, since adding or subtracting a constant does not change softmax. P has positive entries in exact arithmetic for finite logits and row sums 1. Context C=PV, so every context row is a convex combination of value rows.

```python
Q, K, V = X @ WQ, X @ WK, X @ WV
S = Q @ K.T / np.sqrt(dk)
E = np.exp(S - S.max(axis=-1, keepdims=True))
P = E / E.sum(axis=-1, keepdims=True)
C = P @ V
```

Example: S=[[0,0],[0,1]], V=[[2],[6]]. Then first row P=[0.5,0.5], second=[1/(1+e),e/(1+e)]. Output is [4,(2+6e)/(1+e)]^T ≈ [4,4.924]^T. The context is not a dot product of logits with values: softmax creates weights first.

For H heads calculate C_h independently, concatenate along features, then U=X+Ccat WO. Separate heads can attend differently. The residual adds the original input and preserves a direct gradient path. No causal masking is needed for this task; masked logits do not obey the same unmasked rank proof.

## 5. MLP, classifier and training objective

MLP: Z=U W1+b1, F=tanh(Z), R=U+F W2+b2. The residual dimension remains d. The classifier uses the query row R[-1]: z=R[-1] Wc+bc. Let p=softmax(z) and one-hot label t. Cross-entropy L=-log p_y = log(sum_j exp(z_j))-z_y. Calculate log-sum-exp stably as m+log(sum exp(z-m)), m=max(z). With equal logits L=log(q).

```python
Z = U @ W1 + b1
F = np.tanh(Z)
R = U + F @ W2 + b2
z = R[-1] @ Wc + bc
m = z.max()
loss = m + np.log(np.exp(z-m).sum()) - z[y]
```

Why tanh? It is smooth, making finite differences straightforward. This is a design choice, not a requirement. A nonlinear MLP adds expressive power beyond linear combinations of projected inputs. Classification accuracy is the fraction of labels equal to argmax(z); it is not differentiable, so train using cross-entropy instead.

## 6. Complete backward derivation

Notation: G_M is the upstream gradient dL/dM. Forward intermediates must be cached before updating parameters. All gradients below are for one sample; mean across samples exactly once.

### Classifier and loss

Derivative of log-sum-exp w.r.t. z_j is p_j, and derivative of -z_y is -t_j; therefore G_z=p-t. Using the matrix multiplication rule, G_Wc=outer(R[-1],G_z), G_bc=G_z, G_R is zero except its last row G_z Wc^T. Only the query position directly contributes to loss; attention distributes that gradient to the other tokens.

### MLP

For R=U+F W2+b2, G_W2=F^T G_R, G_b2=sum_rows G_R, G_F=G_R W2^T. Since tanh'(Z)=1-tanh²(Z), G_Z=G_F ⊙ (1-F²). For Z=U W1+b1, G_W1=U^T G_Z, G_b1=sum_rows G_Z, G_U=G_R+G_Z W1^T. The first term is the residual path. Broadcasting a bias means its gradient sums all rows.

### Output projection and heads

U=X+Ccat WO gives G_WO=Ccat^T G_U, G_Ccat=G_U WO^T and a direct G_X=G_U. Split G_Ccat across head slices into G_C_h. For one head C=PV, G_P=G_C V^T and G_V=P^T G_C.

### Softmax backward

For one row p, derivative dp_i/ds_j = p_i(δ_ij-p_j), derived by quotient rule. Its Jacobian J=diag(p)-pp^T. It is symmetric, so J^T g=Jg=p⊙(g-dot(p,g)). Apply row-wise, without constructing T separate Jacobians:

```python
G_P = G_C @ V.T
G_V = P.T @ G_C
G_S = P * (G_P - (G_P * P).sum(axis=-1, keepdims=True))
G_Q = G_S @ K / np.sqrt(dk)
G_K = G_S.T @ Q / np.sqrt(dk)
```

The last two formulas follow from S=QK^T/sqrt(dk) and the product rule. G_S sums to zero per row, since sum p=1. The Jacobian is PSD: v^T J v = sum p_i v_i² - (sum p_i v_i)² = variance under p ≥0. Also J1=0, expressing shift invariance. For strictly positive p, only constant vectors have zero variance, hence rank(J)=T-1.

### Input projections

From Q=XWQ, G_WQ=X^T G_Q and contribution G_X=G_Q WQ^T. Similarly G_WK=X^T G_K and G_WV=X^T G_V. Add input contributions G_Q WQ^T+G_K WK^T+G_V WV^T for every head to the residual G_U. If inputs are fixed features, G_X is useful for checking but not optimized. All projection gradients use effective weights in the input derivative, even when base matrices are frozen.

### Optimizer

SGD: θ←θ-ηG_θ. If using Adam, maintain m←β1 m+(1-β1)g, v←β2 v+(1-β2)g²; divide m,v by 1-β1^t and 1-β2^t; update θ←θ-η mhat/(sqrt(vhat)+ε). The state and time step must be consistent across parameters. Only trainable parameters receive updates. Do not use gradients from a forward pass after modifying cached weights.

## 7. Numerical verification

For scalar loss f and one component θ_i, Taylor expansion gives f(θ+h e_i)=f(θ)+h f'(θ)+h² f''(θ)/2+O(h³). Subtract the analogous negative perturbation and divide by 2h: numerical gradient = f'(θ)+O(h²). For a vector gradient compare ||g_num-g_hand||₂ / max(||g_num||₂+||g_hand||₂, tiny). Require <10^-6 in float64 on smooth, nontrivial fixtures; exact-zero derivatives separately use a small absolute tolerance (e.g. 1e-10). Choose h≈1e-5, test nearby h if cancellation matters, never tune thresholds to hide bugs. Too small h amplifies floating-point cancellation; too large h increases truncation error.

```python
def finite_difference(loss_fn, theta, h=1e-5):
    g = np.zeros_like(theta, dtype=np.float64)
    for idx in np.ndindex(theta.shape):
        old = theta[idx]
        try:
            theta[idx] = old + h; plus = loss_fn()
            theta[idx] = old - h; minus = loss_fn()
            g[idx] = (plus-minus)/(2*h)
        finally:
            theta[idx] = old
    return g
```

Loss function must perform a fresh forward pass with fixed inputs and no randomness, parameter updates or stale cache. Check individual primitives, attention (including X), the complete tiny model (all parameter tensors), and LoRA in nonzero B and zero B regimes. For θ size n, check requires 2n forward evaluations. Small checker fixtures are essential for the time budget.

## 8. Why the attention logits are low-rank

S = X WQ WK^T X^T / sqrt(dk). Since WQ is d×dk and WK^T is dk×d, rank(WQ WK^T) ≤ dk by the product rank inequality. Multiplying on either side by X or X^T cannot increase rank. Thus rank(S) ≤ min(T,rank(X),dk). This statement is per head for unmasked attention without extra logit bias. The bound need not be tight: zero or dependent columns lower rank. If dk=1, Q and K are column vectors and S is an outer product, at most rank 1.

Softmax is nonlinear, so the rank bound does not transfer to P. Example: S=[[0,0],[0,1]] has rank 1. Row softmax gives P=[[1/2,1/2],[1/(1+e),e/(1+e)]]. Its determinant is (e-1)/(2(1+e)) >0; P has rank 2. Generalize: let S_ij=i log(t_j) with i=0,...,T-1 and distinct positive t_j. S has rank 1; entrywise exp(S)_ij=t_j^i is a Vandermonde matrix with nonzero determinant, so row normalization by an invertible diagonal matrix preserves full rank. In floating point, conditioning can make numerical rank lower, so use small well-separated fixtures.

Full rank P does NOT mean arbitrary attention distributions can be represented. For strictly positive P, log(P_ij/P_iT)=S_ij-S_iT. Therefore the matrix of log-odds relative to a reference column has rank ≤dk. This is a concrete form of the low-rank logit bottleneck, related to the literature mentioned in the assignment (Bhojanapalli et al., 2020; verify exact bibliographic details before citing).

## 9. LoRA: parameterization and derivation

Use the assignment's column-vector form in this section: x in R^din, W0 in R^(dout×din), A in R^(r×din), B in R^(dout×r), c=α/r. Define h=W0x+c B A x. The trainable update ΔW=cBA has rank ≤r. Dense weight has dout din parameters; adapter has r(din+dout). It saves trainable parameters only when r(din+dout)<din dout. Frozen base storage is still needed. In row-based attention store effective Wrow=W0row+c A^T B^T.

Let u=Ax. Differential dh=c(dB)u+cB(dA)x+W_eff dx. Let g=dL/dh. By dL=g^T dh and cyclic trace:

- G_B=c g u^T = c g (Ax)^T (shape dout×r).
- G_A=c B^T g x^T (shape r×din).
- G_x=W_eff^T g.
- If base is trainable, G_W0=g x^T; in LoRA-only training do not update W0.

For row tokens X and upstream G=dL/dY with Y=XWrow, use G_row=X^T G. Then G_col=G_row^T. Chain rule gives G_B=c G_col A^T and G_A=c B^T G_col. Equivalently, with U=X A^T, G_B=c G^T U, G_A=c (G B)^T X. These aggregate contributions across tokens.

```python
c = alpha / r
U = X @ A.T
Y = X @ W0 + c * (U @ B.T)
# upstream G has shape (T, dout)
gB = c * G.T @ U
gA = c * (G @ B).T @ X
gX = G @ W0.T + c * (G @ B) @ A
```

Note: W0 in this code is the row-oriented base. `gA` and `gB` must be computed using the old B and A, before either update. At initialization B=0 implies ΔW=0 and G_A=0; G_B is generally nonzero but can vanish if g=0, Ax=0 or batch gradients cancel. If both factors start at zero, neither moves under ordinary gradient descent. This motivates Gaussian A and zero B.

### Worked numeric example

Let x=[1,2]^T, W0=I, A=[1,0], B=[0,0]^T, r=1, α=2, g=[3,-1]^T. Ax=1; output equals x. G_B=2[3,-1]^T=[6,-2]^T, G_A=[0,0]. With η=0.1, new B=[-0.6,0.2]^T, A unchanged. ΔW=2BA=[[-1.2,0],[0.4,0]], rank 1. New h=[-0.2,2.4]^T. You can verify this using a linear loss g^T h and finite differences.

### Merged vs factorized computation

Merged: W_eff=W0+cBA, then W_eff x. Factorized: W0x+c B(Ax). Associativity and distributivity prove equality in real arithmetic; compare within absolute 10^-12 on bounded float64 inputs. For a matrix-vector product with m outputs and n inputs count mn multiplications and m(n-1) additions. A factorized adapter adds r din + dout r multiplications for two products, r(din-1)+dout(r-1) additions, plus dout scaling multiplications and dout output additions. Premerging costs dout din r multiplications and dout din(r-1) additions, plus dout din scaling and addition each. Repeated inference with cached merged weights uses only dense matvec; compare cost over N inputs: merge_cost+N dense_cost versus N(dense_cost+adapter_cost). Factorized training avoids materializing dense ΔW for the forward pass. Parameter counts, FLOPs, wall-clock time and memory are distinct metrics.

### A caveat: alpha/r scaling

The assignment says changing r with fixed α/r leaves the first update magnitude unchanged. This needs an additional condition; it is not a universal identity. Write G=dL/dW_eff (column convention). At B=0, G_B=c G A^T, G_A=0. After one simultaneous SGD step, B'=-ηc G A^T and A'=A. Therefore ΔW'=-ηc² G A^T A. At fixed c this still depends on A^T A, which depends on rank and initialization.

Counterexample: din=dout=1, G=1, c=1, η=0.1. With r=1 and A=[1], ΔW=-0.1. With r=2 and A=[1;1], ΔW=-0.2. Both have same c. A matched Gram example is A=[1;0], for which update remains -0.1. For iid Gaussian A entries with variance σ², E[A^T A]=rσ² I, so E[ΔW']=-ηc²rσ² G. Choosing variance σ²=1/r holds expected update matrix constant, not necessarily its realized norm or expected norm. A fixed c and identical Gram matrix imply exact equality. Adam has different first-step dynamics; use SGD for this derivation. Report a controlled equality and counterexample; confirm intended interpretation with instructor.

## 10. Spectral analysis and approximation

### Weight products

For each head collect SVD of WQ WK^T (d×d). Collect WV WO_h (d×d), where WO_h is the corresponding dv×d block of the output projection. Since C_h WO_h = P_h X WV WO_h, this is the value-output feature transformation. Both products have rank bounded by their inner dimensions dk,dv. The entire attention output sums contributions from heads; do not apply a single-head rank bound to that sum without proof.

### Eckart–Young theorem

For M=U diag(s) V^T, truncating to k components gives M_k=sum_{i≤k} s_i u_i v_i^T. Orthogonality implies ||M-M_k||_F²=sum_{i>k} s_i². The theorem asserts no rank≤k matrix has lower Frobenius error. Proof sketch: any rank-k approximation N has a null space of dimension at least n-k (M has n columns). Choose orthonormal Z spanning n-k directions in that null space. ||M-N||_F²≥||(M-N)Z||_F²=||MZ||_F²=tr(Z^T M^T M Z). By the variational principle, the minimum trace over such orthonormal subspaces is the sum of the smallest n-k eigenvalues of M^T M (including zeros). That equals the discarded squared singular values. Truncated SVD attains the lower bound. With k=0, approximation is zero; k≥rank gives exact reconstruction up to rounding. Tied singular values make singular vectors nonunique: check reconstruction and error, not elementwise U,V equality.

### Nyström-style comparison

Select k landmark indices I. Approximate P by P[:,I] pinv(P[I,I]) P[I,:]. This is a landmark/CUR-style Nyström approximation usable for nonsymmetric attention, not a guarantee of PSD or stochasticity. Shape T×k times k×k times k×T; rank≤k. Singular landmark blocks need pseudoinverse with declared cutoff. For k=T, P pinv(P) P=P by the Moore–Penrose identity. Compare its Frobenius error with the SVD optimum at same rank; Nyström cannot beat the optimum beyond tolerance. Compare runtime and landmark sensitivity, not just error. Dense P computation is still O(T² dk); this comparison is not a claim of an efficient end-to-end attention replacement. For meaningful spectral experiments use longer seeded synthetic feature sequences in addition to T=3 training samples.

### Intrinsic rank of full fine-tuning

Save source checkpoint W_src and target full checkpoint W_full. For every Q,V projection form ΔW_full=W_full-W_src. For nonzero update, energy E(r)=sum_{i≤r} s_i²/sum_i s_i². E(r) is monotone and lies in [0,1]. For zero update report energy fraction undefined or an explicitly labeled convention; do not divide by zero. Compare E(r) with LoRA rank-sweep accuracy and loss. A high E(r) suggests a low-rank approximation to the observed full update but does not prove LoRA training reaches that approximation. Full fine-tuning also changes other weights, so include a controlled Q/V-only dense baseline if feasible to isolate parameterization effects.

Exactly solvable teacher: choose ΔW*=U diag(s) V^T with known rank k, freeze W0, use inputs forming identity basis, targets (W0+ΔW*)x. Squared error over basis is proportional to ||ΔW-ΔW*||_F². For r≥k choose B=U_k diag(s/c), A=V_k^T (pad zeros if necessary, c≠0), so exact representation is possible. For r<k optimal residual is discarded singular-value energy. This proves representability, not convergence of nonconvex factorized optimization.

## 11. Cross-domain links

### Markov chains

P is row-stochastic: P1=1. Therefore 1 is a right eigenvalue. The infinity operator norm is 1, so all eigenvalues satisfy |λ|≤1 and spectral radius is exactly 1. Positive finite-logit P is strictly positive in exact arithmetic: Perron–Frobenius implies simple leading eigenvalue 1 and all other eigenvalues have modulus <1. A stationary probability row π satisfies πP=π, not Pπ=π for column π. Repeated application of a fixed P to features resembles Markov averaging; actual attention changes with inputs and layers, so fixed-chain convergence does not automatically apply to the model. Nearly one-hot rows can make P nearly reducible and floating point may underflow entries to zero. Compare spectra of uniform P=11^T/T (rank 1, eigenvalues 1 and 0) and nearly identity P (often full rank, eigenvalues close to 1).

### Proper orthogonal decomposition (POD)

In mechanics, a matrix M of simulation snapshots is compressed into dominant orthogonal modes. Truncated SVD gives modes minimizing squared reconstruction error across snapshots. The same minimization applies to full fine-tuning ΔW, where singular directions with largest squared singular values capture most energy. This is a mathematical analogy, not a claim that the model obeys mechanical laws. Demonstrate with a seeded matrix built from a few dominant modes plus noise, compare its spectrum and reconstruction curve to the measured ΔW.

## 12. Complete proposed 24-problem set

Each entry specifies a primary reference answer, at least two invariants, two adversarial variants, and a generator family. Codex must expand every entry into a standalone statement and full step-by-step worked solution (not just these outlines). Invariants must be evaluated on submission data, not only reference values. Unless specified: float comparisons atol=1e-10, rtol=1e-8 for bounded float64; rank uses explicit SVD threshold; gradient relative error strictly <1e-6. Generate 50 distinct ordinary instances with seeded numerical inputs and separately execute edge cases. Preserve required structure in generators, and avoid generating accidental rank-deficient matrices for exact full-rank claims. Use independent oracles as described.

### Attention foundations

**P01 — Bilinear rank bound.** Answer: M=WQ WK^T, rank(M)≤dk. Reference: explicit outer-product sum and SVD. Invariants: reconstruct M; rank≤min(rank(WQ),rank(WK)). Edges: dk=1; zero/dependent columns. Generator: bounded random projections, dimensions and dk varied.

**P02 — Logit rank.** Answer: S=XMX^T/sqrt(dk); rank≤min(rank(X),dk,T). Reference direct dot products. Invariants: equality of two multiplication orders; rank bound. Edges: all X rows identical; zero X. Generator: random X/projections, variable sequence sizes.

**P03 — Rank increase under softmax.** Answer: Vandermonde example of Section 8, exact determinant via product of node differences divided by row sums. Invariants: rank(S)=1; P rows sum 1 and rank(P)=T in well-conditioned ordinary cases. Edges: repeated t nodes (rank loss); near-coincident nodes (numerical tolerance). Generator: distinct positive t with small T, controlled conditioning.

**P04 — Stable softmax.** Answer: row probabilities via shifted exponentials/direct moderate logits. Invariants: row sums 1; shift invariance. Edges: logits ±1000; all equal or T=1. Generator: random logits and row shifts.

**P05 — Softmax Jacobian.** Answer J=diag(p)-pp^T. Invariants: J1=0; PSD eigenvalues≥-tol; central difference. Edges: saturated p; T=1. Generator: seeded moderate logits of varying lengths.

**P06 — Attention context.** Answer C=PV via explicit weighted sum. Invariants: each coordinate within min/max of V; uniform P yields row mean. Edges: constant V; single token. Generator: random probability rows and values.

**P07 — Softmax backward.** Answer G_S=p⊙(g-dot(p,g)). Invariants: equals explicit Jg; row gradient sum 0; finite difference. Edges: constant upstream gradient; saturated logits. Generator: seeded logits/upstream matrices.

**P08 — Attention projection gradients.** Answer Section 6 formulas, checked against central differences of scalar <G,C>. Invariants: every parameter gradient passes; G_X passes and shape matches. Edges: dk=1; identical/zero input rows (zero gradients use absolute checks). Generator: tiny X and weights, nontrivial upstream gradients.

**P09 — Multi-head output.** Answer Ccat WO=sum C_h WO_h. Invariants: both forms equal; head permutation with matching WO blocks leaves output unchanged. Edges: one head; zero head or mismatched head order negative test. Generator: H=1–4, varying small matrices.

**P10 — MLP gradients.** Answer Section 6 MLP formulas. Invariants: finite differences for W1,W2,b1,b2,U; zero W2 removes nonlinear contribution to G_U. Edges: saturated tanh; zero W2. Generator: seeded U, weights, upstream G_R.

**P11 — Cross-entropy.** Answer logsumexp(z)-z_y and p-t. Invariants: gradient sums zero; shift invariant loss and finite difference. Edges: equal logits (log q); extreme logits. Generator: random logits, classes and labels.

**P12 — Full model backpropagation.** Answer numeric gradient for every tiny model parameter via independent finite differences. Invariants: each tensor relative error threshold; loss/gradient shapes and finite outputs, frozen fixed features unchanged. Edges: T=1 toy fixture; zero head weights or uniform logits. Generator: tiny model configurations and sample/upstream data. Keep this checker bounded; use small d rather than full training model.

### LoRA and optimization

**P13 — Adapter rank and parameter count.** Answer ΔW=cBA, count r(din+dout). Invariants: rank≤r; direct product matches update. Edges: B=0; r≥min(din,dout) (no guaranteed savings). Generator: seeded sizes, c and factors.

**P14 — LoRA gradients.** Answer G_A,G_B from Section 9, plus G_x. Invariants: finite difference each tensor; row and column formulations agree. Edges: B=0; c≠1 catches missing scaling. Generator: random factors, X, upstream, nonunit c.

**P15 — Zero initialization.** Answer ΔW=0, G_A=0, G_B=c G A^T. Invariants: output equals base; G_B nonzero for constructed nondegenerate fixtures. Edges: Ax=0; A=B=0. Generator: Gaussian A and nonzero upstream with seeded fixtures, screen ordinary zero G_B.

**P16 — Merge equivalence and FLOPs.** Answer Section 9 expressions. Invariants: output absolute error≤1e-12 on bounded inputs; operation counts match scalar-loop instrumentation. Edges: r=1; zero B or r large. Generator: bounded X, shapes, rank, c; vary inference repetitions.

**P17 — First SGD update and alpha/r.** Answer -ηc² G A^T A. Invariants: explicit one-step update matches formula; matched Gram implies equality at fixed c. Edges: different Gram at same c; zero A or G. Generator: vary r, η,c,G; paired Gram-preserving padded fixtures. Include Gaussian expectation analysis separately in worked solution.

**P18 — Freezing and update integrity.** Answer parameter vector after one SGD step, trainable keys only. Invariants: frozen arrays bitwise unchanged; adapter change equals -η gradient and loss decreases for a controlled smooth quadratic with suitable η. Edges: zero gradient; accidental base update mutant. Generator: small quadratic teacher, safe η derived from curvature. Do not require arbitrary deep model loss to decrease each stochastic step.

### Spectral verification

**P19 — SVD and Eckart–Young.** Answer constructed singular spectrum and best rank-k Frobenius error. Invariants: reconstruction matches; residual norm equals tail energy. Edges: k=0 or k≥rank; repeated singular values or zero matrix. Generator: orthogonal factors via QR and known spectra, variable k.

**P20 — Effective rank.** Answer entropy formula Section 2. Invariants: scaling by positive scalar does not change effective rank; 1≤r_eff≤rank for nonzero exact-rank fixtures with consistent cutoff. Edges: zero matrix; equal or extremely concentrated positive spectrum. Generator: positive bounded singular values, random orthogonal bases. For near-zero spectra document consistent threshold handling.

**P21 — Nyström versus SVD.** Answer landmark approximation from explicit selected blocks/pseudoinverse, optimal SVD residual. Invariants: approximation rank≤k; error≥SVD optimum within tolerance. Edges: singular landmark block; all landmarks (exact recovery). Generator: seeded nonsymmetric row-stochastic P, sizes/landmarks, controlled pinv cutoff.

**P22 — Value-output spectrum.** Answer WV WO_h and known singular values on constructed matrices. Invariants: rank≤dv; P X WV WO_h equals sequential multiplication. Edges: rank-deficient WV; zero WO_h. Generator: random orthogonal factors and known diagonal spectrum, random X/P.

**P23 — Intrinsic rank and exact LoRA teacher.** Answer E(r), optimum residual and explicit factors for ΔW*. Invariants: energy monotone in r; reconstruction exact when r≥rank and residual matches tail below rank. Edges: zero ΔW* (undefined energy handled); rank threshold r=k-1 versus k. Generator: known spectra and nonzero c, varying r and orthogonal factors.

**P24 — Markov/Perron–Frobenius spectral properties.** Answer row-stochastic P with eigenvalue 1 and spectral radius 1; stationary vector via independent constrained solve or constructed positive stochastic fixtures. Invariants: P1=1; πP=π, sum π=1, π≥0; |λ|≤1+tol. Edges: uniform rank-1 P; near-identity P with nearly repeated eigenvalues (or identity where stationary distribution is not unique, accept any valid distribution). Generator: seeded strictly positive matrices normalized row-wise, bounded conditioning for unique ordinary stationary distribution.

## 13. How the checker system works

A problem is not a Python unit test alone. It has a question, a submitted answer, an independent answer oracle, named invariants and a generator. Example P17 asks for a first update; a candidate submits matrices and perhaps a claimed norm. The checker derives expected update independently from input data and compares the candidate, not itself.

```python
def check(submission, task):
    # illustrative P17 checker, not the final complete implementation
    A, G, c, eta = (task[k] for k in ('A','G','c','eta'))
    expected = -eta * c**2 * G @ (A.T @ A)
    actual = np.asarray(submission['delta'])
    valid = actual.shape == expected.shape and np.isfinite(actual).all()
    ok = bool(valid and np.allclose(actual, expected, atol=1e-10, rtol=1e-8))
    bound = bool(valid and np.linalg.matrix_rank(actual) <= A.shape[0])
    checks = {'formula': ok, 'rank_bound': bound}
    return {'passed': all(checks.values()),
            'score': sum(checks.values())/len(checks),
            'invariants': checks}
```

The production checker additionally records measured/expected values, tolerances, catches malformed or missing submissions, verifies the explicit SGD construction and matched Gram case, and returns serializable Python types. Independent references should use analytic formulas, tiny direct loops or central differences, never call the implementation under test to compute the expected answer. Mutation testing demonstrates rejection of incorrect submissions (e.g. omitted c, wrong softmax axis, incorrect transpose, frozen drift, NaN). A checker passing only correct answers is not sufficient evidence of discrimination.

Example worked solution structure: P15 step 1 substitute B=0 into ΔW=cBA (zero-matrix multiplication); step 2 substitute in h (additive identity); step 3 apply chain rule G_A=cB^T g x^T=0; step 4 use G_B=cg(Ax)^T (outer-product rule), nonzero if g and Ax nonzero and c nonzero for one sample. Verify with finite differences, then separately test Ax=0 and both factors zero. Codex must produce this detail for all 24 problems and explain each edge-case rationale.

## 14. Code map and execution

| Module | Responsibility | Equations to locate |
|---|---|---|
| data.py | Seeded task, fixed encoding, disjoint split | y=(a+b) mod q |
| ops.py | Stable softmax, CE, tanh, numerical gradients | Sections 4–7 |
| attention.py | Head forward/backward and caching | Q,K,V,S,P,C, projection gradients |
| lora.py | Factorized/merged weights, A/B gradients | Section 9 |
| model.py | Residual MLP, classifier, gradient aggregation | Sections 5–6 |
| optim.py | SGD or Adam, trainable parameter filter | Section 6 |
| train.py | Train/evaluate, checkpoint, time budget | Mean loss, accuracy |
| spectral.py | SVD, rank, energy, effective rank, Nyström | Sections 2, 8, 10 |
| experiments.py | Source/target comparison and output files | Sections 10, 15 |
| problemset/* | Registry, tasks, references, checkers, runner | Sections 12–13 |

Suggested Windows setup (from repository root):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m problemset.run_all --seeds 50 --output results/checks.json
.\.venv\Scripts\python.exe -m scripts.run_experiments --config smoke
.\.venv\Scripts\python.exe -m scripts.run_experiments --config full
```

The commands are the proposed interface, to be implemented by Codex. On Unix use `.venv/bin/python`. No activation is necessary if using the explicit interpreter. Installation needs local wheels or one-time package access; later execution must not require internet. Check `python --version` for 3.10.4 and interpreter path. Read the actual generated guide alongside source files; this guide describes intended modules, not verified existing code.

## 15. Experimental methodology

1. Pretrain source model on seeded modular addition. Log epoch loss, accuracy and time. Save checkpoint and split. Report baseline and validation/test, without claiming guaranteed generalization.
2. Clone exact checkpoint for each target experiment. Full fine-tuning trains all weights; LoRA freezes base and trains only Q/V adapters. Same data split, comparable update budget, seeds, evaluation procedure. Optionally dense Q/V-only baseline to isolate update-rank effects. Hyperparameter tuning must not use held-out test.
3. Run r=1,2,4,8 where valid and at least three seeds within budget. Save trainable counts, train/test loss and accuracy, elapsed CPU run time. For each head collect source and adapted spectra of WQ WK^T and WV WO_h, full ΔW spectra and attention P. Also collect longer seeded inputs to see rank behavior beyond T=3.
4. Compare E(r) curves with LoRA performance; evaluate SVD versus landmark approximation at each k, compare residual and timing. Explain whether small-rank updates capture most observed energy; do not assume correlation implies causal relationship. Evaluate the known-rank teacher independently.
5. Test scaling with fixed c, fixed per-entry variance versus variance 1/r, plus matched Gram controls; distinguish update matrix mean, Frobenius norm and variance. Report actual results, including failed hypotheses.

Suggested artifacts: CSV rows per seed, mode, rank and epoch; JSON containing spectral values, run configuration and checker outcomes; SVG plots from standard library (no extra numerical libraries). Log actual wall-clock time per checker and full training run. The 30-minute budget applies per full training run; keep total suite practical too. Enforce time limits and report timeout failures. Report mean and spread across seeds rather than cherry-picking. No performance results exist yet.

## 16. Discovery log, report and defense

Maintain discovery log entries with hypothesis, planned test, observed result, interpretation, and follow-up. Example hypotheses (not completed results): softmax preserves rank; LoRA rank r always matches full tuning; fixed c makes first update invariant; near one-hot P is always rank 1. The first and third have analytic counterexamples above; the second depends on task/optimization and the fourth is false (near identity can be full rank). Record actual experiments and dead ends when Codex runs them. Link Markov and POD theory to measured spectra.

Report outline follows the assignment: motivation and syllabus link (1–2 pages); mathematics and proof sketches (2–3); problem-set design including invariants, edge rationale and generators (3–4); results and worked examples (2–3); discovery log (1–2); individual contributions (0.5). Target 10–15 pages. Do not present this learning guide as the final report; report actual implementation evidence and actual team contributions. Presentation (15 minutes): motivation 1 min, architecture 2, gradients and verification 3, rank/LoRA derivations 3, experiments 3, checker demonstration 2, limitations and conclusion 1. Suggested roles: forward/backward; LoRA/training; spectral analysis; checkers/generator. Each member should understand the entire forward flow and defend their own contribution.

### Self-test questions for oral defense

- Why can rank(S)≤dk but rank(P)=T? Show a 2×2 example and explain nonlinearity.
- Derive softmax backward from its Jacobian. Why does each row gradient sum to zero?
- Why are Q and K gradients transposed differently? Use the product rule and shapes.
- Why does B=0 allow adaptation but A=B=0 prevent it initially?
- Derive the first SGD update in effective weight space. What assumption is missing from the assignment's scaling statement?
- Why is the best rank-k residual the singular-value tail? Explain the null-space lower bound.
- Why is a low-rank full-tuning update not proof of successful LoRA training?
- Why does P have eigenvalue 1? What happens if P is nearly identity?
- How do you ensure a checker rejects wrong answers? Demonstrate one mutant.
- Why is decreasing loss not enough? Explain independent finite-difference verification and exact teacher case.

## 17. Recommended learning sequence

First review rank, SVD, norms and matrix calculus (Sections 2, 8, 10). Implement or inspect softmax and one-head attention by hand using the tiny examples (Sections 4, 6). Next study the MLP, classifier and complete backpropagation (Sections 5–7). Do not move on until central differences agree. Then learn the LoRA factorization, zero initialization and scaling derivation (Section 9). Finally examine the spectral experiments, 24 checkers, cross-domain links and actual results. For each module, trace one sample with small matrices, record array shapes, reproduce one derivative on paper, and deliberately introduce a bug to observe the checker catching it.
