# Problem statements

Generate any P01–P20 task by calling `generate(number, seed, variant)`. Inputs and variant names are public. Uppercase input keys can represent matrices or dictionaries as specified by the generator. Use the output fields below. Default maximum absolute residual is strictly below 10⁻¹⁰+10⁻⁸ max|expected|. Integers are exact. Gradient tensors require relative error strictly below 10⁻⁶ in float64, with absolute error below 10⁻¹⁰ for numerically zero gradients. P13 also tests absolute merge agreement below 10⁻¹². P14 allows a scaled 10⁻¹² rank-tail threshold to absorb product rounding. Every problem has ordinary seeds 0–49 and the two named variants. Use the guide for the worked solutions.

## P01 · Bilinear and logit rank

Given X and Q/K projection weights, submit `M,S,rankM,rankS`. Verify the bilinear identity and both width bounds.

Variants. `one_channel` restricts the logits to one outer product. `zero_query` makes both matrices zero.

## P02 · Rank after softmax

Given positive nodes, submit `S,P,det,log_odds`; use powers 0 through T−1 and the last column as reference. Verify stochastic rows, rank-one logits and their log-odds constraint.

Variants. `repeated_nodes` duplicates columns; `close_nodes` distinguishes exact and numerical rank.

## P03 · Stable row softmax

Given Z and one shift per row, submit `P,shifted`. Verify row normalization, nonnegativity and equality under row shifts.

Variants. `extreme` raises one input by 1000. `uniform` makes all choices equally likely.

## P04 · Softmax Jacobian and reverse mode

Given logits and upstream G, submit one `J` per row and the vector-Jacobian derivative `G`. Verify the constant null direction, positive semidefiniteness and Jacobian adjoint.

Variants. `saturated` can underflow the alternatives. `singleton` has a constant probability.

## P05 · Convex attention context

Given probability rows P and values V, submit `C,uniform` for P and uniform weights. Check coordinate bounds and identical uniform rows.

Variants. `constant_values` collapses both bounds. `singleton` must reproduce its only value.

## P06 · Attention derivatives

Given X, projection weights and upstream context derivative G, submit `Q,K,V,X` as derivatives of ⟨G,C⟩. Check central differences and that the projection gradients lie in the image of Xᵀ.

Variants. `one_channel` removes the width scale. `zero_input` makes projection gradients zero while the input derivative may persist.

## P07 · Multi-head ordering

Given head context blocks C and output blocks W, submit `out,perm` with normal and jointly reversed head order. Verify the block-sum result and triangle bound.

Variants. `single_head` eliminates permutation effects. `zero_head` removes one block's contribution.

## P08 · Residual MLP derivatives

Given X, MLP parameters and G, submit `X,W1,W2,b1,b2` for the derivatives of the residual output paired with G. Check bias reductions and the zero-second-layer residual identity.

Variants. `saturated` nearly cancels a tanh derivative. `zero_second` blocks the hidden path.

## P09 · Cross-entropy

Given logits Z, labels Y and shifts, submit mean `loss`, gradient `G` and `shifted` loss. Check central differences, zero row gradient sums and shift invariance.

Variants. `equal_logits` gives log class count. `extreme` probes overflow and cancellation.

## P10 · Complete model derivatives

Given model P, head count H, scale C, batched X and labels Y, submit `loss,X` and every parameter gradient under its input key. Check central differences and classifier shift symmetries.

Variants. `singleton` makes attention independent of Q and K. `adapter_initialization` checks all derivatives at zero B.

## P11 · Adapter size and zero initialization

Given W, A, zero B, inputs X, upstream G and scale C, submit `delta,output,A,B,count`. Here delta uses column orientation and A/B are gradients. Verify base output, zero A gradient and the update rank bound.

Variants. `zero_activation` also kills B's gradient. `oversized_rank` can cost more than a dense weight.

## P12 · LoRA derivatives

Given one adapted linear layer and upstream G, submit `A,B,X` as gradients of the paired output. Check finite differences, the factor gauge identity and the input adjoint.

Variants. `zero_B` makes A's derivative zero. `omit_scaling_trap` uses nonunit c and exposes omission of the multiplier.

## P13 · Merge equivalence and FLOPs

Given row base W, factors, X, scale C and inference repetitions N, submit `merged,factor,flops`. The three FLOP fields are cached-merge total, factorized total and first strictly cheaper integer repetition. Verify both orders within absolute 10⁻¹² and the crossover.

Variants. `rank_one` has zero additions per length-one dot. `zero_B` retains the operation count for the stated execution path.

## P14 · First SGD step

Given A, one-row-extended A2, effective column gradient G, C and eta, submit `A,A2` as the two effective updates. Check their Gram difference and discarded singular-value tail.

Variants. `matched_gram` adds a zero row. `different_gram` adds a nonzero row at identical c.

## P15 · Frozen parameters

Given A, frozen W, target Y and eta, submit `A,W,loss` after one step on .5||A−Y||². Supply no update to W. Verify bit patterns and objective descent.

Variants. `zero_gradient` starts at the minimizer. `frozen_drift_trap` detects even a one-ULP base change.

## P16 · Eckart–Young and effective rank

Given orthogonal U,V, spectrum S, K and positive scale, submit `s,reconstruct,low,tail,effective,scaled`. Verify the rank budget, reconstruction residual and scale invariance.

Variants. `zero_matrix` gives zero spectrum and effective rank 0. `tied_spectrum` permits nonunique singular vectors and possibly multiple optimal truncations.

## P17 · Attention approximation

Given logits Z and K, use the first K landmarks. Submit `P,N,tail,error` with Nyström matrix N, optimal Frobenius error and actual Nyström error. Check the rank budget and SVD lower bound.

Variants. `singular_landmarks` requires a pseudoinverse. `all_landmarks` invokes the Moore–Penrose reconstruction identity.

## P18 · Value-output map

Given WV, a head's O block, X and P, submit `M,Y,s` for the product, transformed context and singular values. Verify associativity and the value width rank bound.

Variants. `dependent_values` repeats a value column. `zero_output` gives rank zero.

## P19 · Intrinsic rank and exact teacher

Given the constructed target factors, K and C, submit `update,s,energy,residual`. Energy covers ranks 0 through 4 and uses zeros at zero target. Check rank budget, monotone energy and achieved residual.

Variants. `zero_target` tests the zero convention. `below_rank` requires a nonzero optimal residual. Ordinary cases have sufficient rank.

## P20 · Markov attention

Given logits Z, submit `P,pi,radius,s,rank`. Compute the stationary row distribution, spectral radius, singular values and numerical rank. Verify both eigenvector identities and unit probability mass.

Variants. `uniform` has rank one. `nearly_identity` clusters the spectrum near one and makes the stationary equation sensitive.
