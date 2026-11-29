# Spectral Anatomy of Attention & LoRA
Mathematics of Computing capstone · Topic 1

## 1. Motivation and syllabus connection

Attention creates a data-dependent linear combination of token features, while low-rank adaptation (LoRA) restricts the change of selected model weights. Both involve low-rank factorizations, but they concern different matrices. We ask which ranks are structural, which depend on numerical threshold, and how well a low-rank update captures the weight change observed in dense tuning. The artefact is a small trainable system that makes those distinctions measurable.

The project brings together the product rank inequality from linear algebra, the Frobenius-norm approximation theorem from numerical linear algebra, and the chain rule from multivariable calculus. The calculations are implemented by hand in NumPy, so every derivative can be checked in isolation. Row normalization connects attention to Markov transition matrices. The same orthogonal truncation used to approximate updates gives optimal linear reconstruction of snapshot ensembles in proper orthogonal decomposition.

Inputs are the ordered pairs of residues modulo 5. Two token positions encode operands and a third token asks for the result. The source task is addition. Target tuning learns the modified rule (a+2b) mod 5 using the same features. Each seed produces 17 training pairs, four validation pairs and four test pairs. The data are generated offline from the seed.

We compare two tuning modes from the same source checkpoint. Dense tuning modifies every parameter. LoRA freezes the base arrays and modifies the query and value projections through two factors per weight. Sweeping ranks gives a direct comparison with the singular energy in the dense reference update. The single small dataset allows mathematical inspection and fast reruns, while giving only a coarse estimate of generalization.

<!-- page -->

## 2. Mathematical background · Attention and backpropagation

Rows of X represent tokens. In a head, WQ and WK have shape d by k and WV has shape d by v. Form Q=XWQ, K=XWK and V=XWV. Then S=QK^T/sqrt(k), P=softmax_rows(S) and C=PV. Contexts from H heads concatenate along their feature axis. The result passes through an output matrix and adds to X. A second residual wraps an affine/tanh/affine MLP, and a classifier reads the final token.

The columns of AB belong to the image of A. Applying this fact to the transpose also bounds its rank by rank(B). Hence the rank of WQ WK^T is at most k, and the rank of S is at most min(k, rank X). In contrast, S=[[0,0],[0,1]] has rank one and gives det P=(e-1)/(2(1+e)), which is positive. More generally the exponential of S_ij=i log t_j has entries t_j^i and is Vandermonde. Row normalization divides its determinant by positive row sums. Relative log-odds still equal S_ij-S_iT, so the narrow score map constrains representable attention patterns even with full-rank P.

For a scalar objective with upstream gradient G on AB, product differentiation followed by a trace rearrangement gives G B^T for A and A^T G for B. For a row softmax p, quotient differentiation gives J=diag(p)-pp^T. In reverse mode J^T g=p*(g-p^Tg), and the gradient sums to zero. For C=PV, the adjoints are gP=gC V^T and gV=P^T gC. For S the adjoints are gQ=gS K/sqrt(k) and gK=gS^T Q/sqrt(k). The input receives these branches plus the residual. The elementwise derivative of tanh is 1-tanh^2, broadcast biases sum their row derivatives, and mean cross-entropy seeds the classifier with (p-one_hot)/N.

<!-- page -->

## 2. Mathematical background · LoRA and spectral analysis

In the column convention, W=W0+cBA, c=alpha/r, with A of shape r by din and B of shape dout by r. The increment rank is bounded by r and the trainable parameter count is r(din+dout). Pairing the differential c(dB)Ax+cB(dA)x with output upstream g yields gB=c g (Ax)^T and gA=c B^T g x^T. With B zero, the output equals the base output and gA is zero. Gaussian A can produce a nonzero gradient for B. The code transposes the weight update for row tokens.

If G is the effective weight gradient, one simultaneous SGD step at B=0 gives B'=-eta*c*G*A^T and A'=A. It follows that the first weight update is -eta*c^2*G*A^T*A. Matching Gram matrices makes fixed-c updates identical. Changing the Gram matrix can change the update even with fixed c. For Gaussian entries with variance sigma^2, E[A^T A]=r sigma^2 I. The expectation of the update can remain fixed under variance 1/r. Each realized update is still random.

For singular values s_1 through s_n, truncated SVD attains squared error sum_{i>k} s_i^2. Any rank-k competitor has at least n-k right null directions. Restricting the squared error to those directions and applying the variational trace inequality gives the same tail as a lower bound, proving optimality. Captured energy uses squared singular values, whereas entropy effective rank normalizes the singular values themselves. The zero matrix has effective rank zero and undefined normalized energy.

The landmark method uses P[:,I] pinv(P[I,I]) P[I,:], where I selects k indices. The inner cutoff handles singular blocks. Product rank is at most k and the same-rank SVD error is a lower bound. Approximation timings begin after P is formed.

<!-- page -->

## 3. Problem-set design · Attention and differentiation

All twenty problems have machine-checkable outputs. Inputs are numeric dictionaries with a seed and variant. Answers are dictionaries of arrays or scalars. The checker validates the shape and finite real range of every required field, compares it with an oracle and tests named identities on the submitted result. The score is the fraction of passed records. The problem passes when all records pass.

| Problem | Mathematical verification | Adversarial strategy |
|---|---|---|
| P01 Bilinear rank | Product equality and width bound | One query dimension or zero weights |
| P02 Softmax rank | Stochasticity, log odds and determinant | Repeated and near-coincident nodes |
| P03 Stable softmax | Row sums and shift invariance | Large or constant logits |
| P04 Jacobian | PSD, constant null vector, adjoint | Saturated and singleton rows |
| P05 Context | Convex bounds and uniform mean | Constant and singleton values |
| P06 Head derivative | Central differences and column spaces | One channel and zero input |
| P07 Head ordering | Paired permutation and triangle bound | A single head and a zero head |
| P08 MLP derivative | Central differences and bias sums | Tanh saturation and zero second layer |
| P09 Cross-entropy | Shift invariance and zero-sum adjoint | Equal and extreme logits |
| P10 Model derivative | Every tensor, classifier shift symmetry | Single token and adapter initialization |

These tasks separate the effect of individual operations from the behavior of the full classifier. For example, zero inputs suppress the head's weight derivatives, yet the value path can pass an input derivative. A singleton softmax suppresses query and key derivatives structurally. Such exact-zero cases help catch checks that would divide by a tiny numerical norm.

P04 checks the complete Jacobian as well as the vector-Jacobian product. A matrix can match a derived formula and still be applied incorrectly by switching axes or contracting with the wrong direction. The independent oracle perturbs every input entry, and the adjoint invariant ties the submitted Jacobian to the submitted reverse derivative.

<!-- page -->

## 3. Problem-set design · Adaptation and spectrum

| Problem | Mathematical verification | Adversarial strategy |
|---|---|---|
| P11 Initialization | Zero A gradient and base output | Zero features and oversized rank |
| P12 Adapter derivative | Central differences and factor symmetry | Zero B and nonunit scale |
| P13 Merge and FLOPs | Absolute agreement and crossover | Rank one and zero B |
| P14 First SGD update | Gram difference and rank tail | Matched and changed Gram |
| P15 Freeze | Bitwise base and quadratic descent | Zero gradient and one-ULP drift trap |
| P16 SVD and entropy | Truncation residual and scale invariance | Zero and tied spectrum |
| P17 Approximation | Rank budget and residual lower bound | Singular block and all landmarks |
| P18 Value-output map | Width bound and associativity | Dependent values and zero output map |
| P19 Intrinsic rank | Monotone energy and exact teacher | Zero and insufficient-rank target |
| P20 Markov attention | Left/right eigenvector identities | Uniform and nearly identity probabilities |

For P13 one scalar multiply and one scalar add each count as one FLOP. A dense product is charged per input. A cached merge also incurs the one-time work of forming the update, scaling and adding it. The factorized path incurs two extra matrix-vector products, a scale and an addition per input. Integer crossover is the first repetition for which the cached merge is strictly cheaper.

P19 starts with a target whose singular values are constructed. Identity teacher inputs turn squared output error into squared Frobenius reconstruction error. If r covers every nonzero singular value, choose A from the right singular directions and B from the scaled left directions. Lower ranks omit a known tail. The exact construction provides an oracle independent of optimization.

P20 probes a mathematical distinction between exact rank and near degeneracy. Near identity P remains full rank, but its spectrum clusters near one. The stationary equation is difficult to solve accurately using an undifferentiated generic numerical method.

<!-- page -->

## 3. Problem-set design · Generators, oracles and reproducibility

Each problem runs 50 ordinary seeds and two named adversarial variants. Input fingerprints include shapes and numerical content to detect seed variations that accidentally generate duplicate inputs. Most ordinary arrays use bounded uniform draws, with sizes varied where the mathematical structure permits. For problems that require known singular directions, orthogonal factors from QR are paired with a prescribed spectrum. The rank-growth problem uses small, well-separated positive nodes in its ordinary instances. Its variants induce exact rank loss and severe conditioning.

The reference path uses scalar or direct matrix identities, an independently written unbatched forward calculation, finite differences and known spectra. The candidate path uses the batched model and library functions. Some core NumPy operations, such as SVD for arbitrary inputs, are shared numerical primitives. They do not make the submitted results self-graded. For tied singular values the checker accepts any admissible rank-k approximation with the right residual.

The runner writes JSON for each instance and a summary CSV. JSON includes the instance identity, fingerprint, elapsed time and every named check. The ordinary comparison uses an absolute floor plus a magnitude-relative term. Mathematical integers have their own exact check. Gradient tensors have a strict relative threshold of 10^-6 and a separate absolute criterion for zero derivatives. Merge agreement uses absolute 10^-12 on bounded fixtures. The P14 numerical rank-tail check tolerates rounding at a scaled 10^-12 level.

Invalid answers enter a shape and type validation path. Mutations exercise missing or transposed fields, NaN, omitted scale, wrong softmax axis, frozen drift and wrong singular tail. Complexity is described by the number of checks per problem, whose observed maxima range from 4 to 25. Human difficulty was not measured.

The reproduction command is python -m problemset.run_all --seeds 50 --output results/checks.json. Python 3.10.4 and NumPy 2.2.6 are used locally. No task execution uses a network service. The complete experiment requires only generated pair IDs, generated probe sequences and the code.

<!-- page -->

## 4. Results · Verification and worked examples

Candidate and reference sweeps each passed 1,040 of 1,040 tasks. Every problem passed 52 of 52. Five unittest methods passed, including four different head counts with and without adapters, all 40 adversarial fixtures, 20 generic wrong-answer mutations and nine targeted mutations. Maximum per-problem relative derivative errors on graded candidates follow.

| Derivative case | Maximum relative error |
|---|---|
| Softmax Jacobian and adjoint | 4.08e-11 |
| Attention projections and input | 4.82e-10 |
| Residual MLP and input | 9.70e-11 |
| Cross-entropy | 1.26e-9 |
| Complete model and input | 5.58e-7 |
| LoRA factors and input | 2.17e-11 |

The checker suite ran in about 1.4 seconds for candidate answers and 2.3 seconds for reference submissions. No checker approached the 10-second cap. Full training fits in CPU time comfortably, with the longest run about 0.205 seconds on this machine. These times are wall-clock measurements. They are not portable benchmarks.

Worked example P02. Take t=[1,2] so the exponentiated rows are [1,1] and [1,2]. Normalize to get P=[[1/2,1/2],[1/3,2/3]]. Its determinant is 1/6, so its rank is 2 despite one nonzero score direction. Taking ratios against the last column yields relative logits 0 and -log 2.

Worked example P19. Let the teacher update be diag(4,2,0) and c=2. Choose A as the first two coordinate row vectors and choose B columns [2,0,0]^T and [0,1,0]^T. Matrix multiplication gives cBA=diag(4,2,0). With only the first factor direction, the error is the remaining singular value, 2. The independent numerical control observed residuals exactly 2 and 0 for ranks one and two.

<!-- page -->

## 4. Results · Dense tuning, LoRA and approximation

The 300-step experiment used seeds 7, 19 and 31. Every target mode started from the corresponding source checkpoint, used the same train split, and ran Adam with learning rate .015. LoRA used c=2 for every rank. The table gives mean final percentages and dense Q/V energy averaged across projections and seeds.

| Mode | Trainable | Train accuracy | Validation | Test | Energy |
|---|---|---|---|---|---|
| Dense | 4021 | 100.0% | 8.3% | 0.0% | |
| Rank 1 | 144 | 72.5% | 0.0% | 8.3% | 76.9% |
| Rank 2 | 288 | 98.0% | 0.0% | 8.3% | 91.1% |
| Rank 4 | 576 | 100.0% | 0.0% | 8.3% | 98.8% |
| Rank 8 | 1152 | 100.0% | 0.0% | 8.3% | 100.0% |

Each LoRA rank had test outcomes of 0%, 0% and 25% in some order. Uniform random prediction has expected accuracy 20% on five classes. The source also reached 100% training accuracy in every seed and 0% test accuracy. Held-out results primarily demonstrate the limits of these runs. Rank two had the lowest mean test loss among LoRA ranks (15.21), but the test data are descriptive and were never used to select a model. The fine-tuning comparison changes the accessible parameter set as well as the factorization. A Q/V-only dense ablation could isolate that distinction in another study.

For the 16-token probe on seed 7 source head 0, the rank-4 SVD error was .0845 and the landmark error 1.5204. Rank 8 reduced them to .0340 and .4725. These approximation calls took tens of microseconds. At the end of dense tuning, the corresponding long-probe attention matrices had numerical rank 16 on all three seeds and effective ranks approximately 4.34, 4.42 and 4.25. Their QK and VO products had rank 12. The attention singular spectra exhibit concentration even when the numerical rank is full.

<!-- page -->

## 5. Discovery log · Hypotheses and numerical dead ends

First-step scaling appeared rank-independent if the explicit multiplier c was held fixed. Deriving the first SGD step retained a Gram matrix. The controlled scalar calculation returned -.1 before and after adding a zero row to A. Adding a unit row instead returned -.2. This test identifies the missing initialization condition. The lecturer should confirm whether the assignment intended a matched Gram action or an expectation under normalized random initialization.

During development the candidate sweep first passed 1,039 of 1,040 tasks. The near-identity stationary calculation returned the wrong vector by about 5.60e-5 even though its linear residual was on the order of 1e-16. A direct equality test on the rounded P was another dead end because shifted exponential row sums can accumulate in different orders. Checking the symmetric logit matrix and row multisets establishes equal exact normalizers. The checker now computes the uniform stationary distribution for that case, and the rerun passed.

The reference sweep independently failed a rank invariant on P14 when a different multiplication order created an extra tiny singular component. The exact rank bound followed from the algebra. The result led to a scaled Frobenius tail criterion on the submitted update, which represents the correct numerical statement. Both candidate and reference runs then passed.

These episodes illustrate why the invariant should follow the mathematical structure. A small linear residual can be compatible with a sizable forward error in an ill-conditioned system. Conversely, a tiny nonzero trailing singular value can reflect rounding instead of a meaningful additional direction. Recording the residual, cutoff and variant lets the reader diagnose the two cases.

<!-- page -->

## 5. Discovery log · Cross-domain connection and interpretation

Consider P as the transition of a finite Markov chain. Multiplying by the constant vector yields P1=1 because total outgoing probability is one. The maximum absolute row sum is one, so no eigenvalue has modulus above one. For strictly positive transition probabilities, Perron-Frobenius theory establishes uniqueness of the stationary probability vector and a strict gap in eigenvalue modulus. The leading eigenvector on the right is constant. The stationary distribution acts from the left.

For the nearly one-hot example with equally strong diagonal logits D, write a=exp(-D). Then P is the sum of the identity scaled by (1-a)/(1+(T-1)a) and the all-ones matrix scaled by a/(1+(T-1)a). The constant eigenvalue is one and each orthogonal direction shares the first coefficient. Those eigenvalues are positive and equal the singular values of the symmetric matrix. As D increases, the system approaches identity and all singular values approach one. For uniform rows the matrix instead projects onto the constant direction and has rank one. The two examples show why spectral concentration must be examined case by case.

A second connection is the use of the same truncated SVD in proper orthogonal decomposition. Minimizing reconstruction energy across a matrix of snapshots uses the same tail-energy objective as compressing the update. In the experiments, high captured weight energy was compatible with poor held-out performance. The SVD theorem quantifies reconstruction of a specific matrix. It does not quantify classification on unseen modular pairs.

The landmark experiment similarly exposed the limits of a rank budget alone. A larger budget did not always improve the fixed-landmark approximation. For seed 7 source head 0 on the long probe, the landmark error rose from 1.248 at rank one to 1.520 at rank four. The landmark formula can amplify weak directions of its inner block. Testing different landmarks or a different task is outside the scope of these measurements.

<!-- page -->

## 6. Individual contributions

Individual attribution requires the group's verified records. No individual contribution information was supplied with the project specification. Group members should record the components they implemented, the verification they performed, and which mathematical result they can defend. The defense notes provide questions and worked examples spanning the components.

The assignment lists group registration and proposal at week 7, artefact and five working problems at week 9, fifteen problems and a generator at week 11, freeze at week 14, and final presentation and questioning at week 15. This package records the artifacts available now. Historical milestones and oral participation require individual or group evidence.

## References

1. Mathematics of Computing, Capstone Project Topics, Sections 1–4, supplied assignment.
2. Bhojanapalli, Yun, Rawat, Reddi and Kumar (2020), Low-Rank Bottleneck in Multi-Head Attention Models, PMLR 119, 864–873. https://proceedings.mlr.press/v119/bhojanapalli20a.html
3. Project1 Learning Guide, supplied educational reference. The companion implementation guide derives the formulas for the actual code and contains all twenty worked answers.

