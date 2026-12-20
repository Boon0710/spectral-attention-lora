# Spectral Anatomy of Attention & LoRA

The model routes information from two integer tokens to one query token, then classifies the query. Read the forward pass first, then trace each gradient back along the arrows. The problem solutions at the end use the same notation as the code.

## Data and dimensions

`data.samples` enumerates the 25 ordered pairs for modulus 5. The seed permutes pair IDs, with `divmod(id, 5)` recovering the two operands. Seventeen pairs train the model and two disjoint groups of four supply validation and test metrics. Source and target share pairs and features but use labels `(a+b)%5` and `(a+2*b)%5`. For (3,4) the labels are 2 and 1. Token indices 0–4 encode operands, 5 encodes the query, and 6–8 encode positions. Each input row has exactly two ones. Position features distinguish the roles of the operands in the target. Remaining coordinates are zero. The data test recomputes both labels from pair IDs.

Let N be batch size, T sequence length, d width, H head count, k query/key width, v value width, f hidden width, q class count. The experiment uses T=3, d=24, H=2, k=v=12, f=32, q=5. The model supports 1–4 heads when H divides d. Most formulas below omit the leading batch axis.

| Array | Shape per sample | Role |
|---|---|---|
| X | T×d | Input tokens |
| WQ, WK, WV | d×k, d×k, d×v | Head projections |
| Q, K, V | T×k, T×k, T×v | Projected tokens |
| S, P | T×T, T×T | Scores and probability rows |
| C, Ccat | T×v, T×Hv | One head and concatenated head contexts |
| O | Hv×d | Combine heads |
| U, R | T×d | Residual states |
| W1, b1, W2, b2 | d×f, f, f×d, d | MLP parameters |
| F | T×f | Hidden activation |
| Wc, bc, z | d×q, q, q | Classifier and query logits |

## Attention forward

`attention.head` forms Q=XWQ, K=XWK and V=XWV. One entry Q[i]·K[j] scores how strongly token i reads token j. If the coordinate products are independent and have variance one, the sum of k products has variance k. Division by √k restores variance one under those assumptions. The code uses `k.swapaxes(-1,-2)` so only the two matrix axes are transposed.

For each row, softmax gives Pᵢⱼ=exp(Sᵢⱼ−mᵢ)/Σₗexp(Sᵢₗ−mᵢ). Factoring exp(−mᵢ) proves that shifting by the maximum mᵢ leaves the distribution unchanged. It also bounds all exponents above by zero. C=PV makes each output row a convex combination of value rows. In the two-token example S=[[0,0],[0,1]] and V=[[2],[6]], the output is [4,(2+6e)/(1+e)]ᵀ≈[4,4.924]ᵀ. P03 checks stability on extreme logits and P05 checks the convex bounds.

`model.forward` concatenates C along the feature axis and computes U=X+Ccat O. Partitioning O into H successive blocks gives the same result as Σ CₕOₕ. The residual keeps the original features available and supplies a direct derivative path. For scalar contexts 2 and 3 and matching blocks 4 and 5, the output is 23. Swapping both pairs preserves the result. P07 verifies both evaluation orders and paired permutation.

## MLP, classifier and objective

`model.mlp` computes Z=UW1+b1, F=tanh(Z), R=U+FW2+b2. The tanh adds a smooth nonlinear transformation at each token. The classifier uses z=R[last]Wc+bc. If U=1 with scalar W1=2, W2=.5 and zero biases, the residual output is 1+.5 tanh(2)≈1.482. The final query row supplies the classifier input because its attention can depend on both operands.

For one label y, L=−log softmax(z)ᵧ=log Σexp(zⱼ)−zᵧ. Algebraically subtract the maximum from both terms to avoid overflow. For z=[0,log 3] and y=1, p=[¼,¾], L=log(4/3)≈.288. `ops.cross_entropy` uses the mean over examples. Its output gradient is (p−one_hot(y))/N, giving [.25,−.25] for this single example. Equal logits yield log q. The softmax derivative of log-sum-exp and derivative of −zᵧ give the two terms directly.

## Manual reverse pass

Write gY for ∂L/∂Y. From D=AB, dD=dA B+A dB. Pair with gD using the Frobenius inner product and move factors around the trace to read off gA=gD Bᵀ and gB=AᵀgD. The gradient is the coefficient of the corresponding differential. Add contributions when a variable feeds more than one branch. For a broadcast bias, each row uses the same parameters, so sum row derivatives.

1. **Classifier.** The last row alone affects z. Compute gWc=R[last]ᵀgz summed across the batch, gbc=Σgz, and put gz Wcᵀ in the last row of gR. Other rows start at zero. For the example above with Wc=[2,−2], the scalar query derivative is 1.
2. **MLP.** Apply the product rule to FW2. Compute gW2=FᵀgR, gb2=ΣgR and gF=gR W2ᵀ. By the chain rule for tanh, gZ=gF⊙(1−F²). Apply the product rule to UW1 to get gW1=UᵀgZ, gb1=ΣgZ. Add the identity residual to give gU=gR+gZ W1ᵀ. In the scalar example with gR=1, gZ≈.0353, gU≈1.0707. `mlp_backward` flattens sample and token axes for the shared parameter products.
3. **Head output.** gO=CcatᵀgU, gCcat=gU Oᵀ, direct gX=gU. Split the feature axis of gCcat back into head slices. That same residual derivative is added to all head input paths in `loss_and_grad`.
4. **Context and softmax.** From C=PV obtain gP=gC Vᵀ and gV=PᵀgC. Differentiate the quotient defining p to obtain Jᵢⱼ=pᵢ(δᵢⱼ−pⱼ). Thus J=diag(p)−ppᵀ, and symmetry gives gS=p⊙(gP−Σp gP) for each row. The scalar Σp gP is the probability-weighted mean of the upstream derivative. With p=[.5,.5] and gP=[2,6], gS=[−1,1]. The row sum vanishes. For any v, vᵀJv=Eₚ[v²]−Eₚ[v]²≥0 by the variance identity.
5. **Scores and projections.** Differentiate QKᵀ/√k to get gQ=gS K/√k and gK=gSᵀQ/√k. In code `ds` already includes 1/√k. Each projection Y=XW contributes XᵀgY to gW and gY Wᵀ to gX. Flattening rows aggregates the weight derivatives across tokens and examples. The mean entered once via gz. The head caches Q, K, V, S, P from the forward pass; no parameters change until backward finishes.

## LoRA and optimization

For a column input x∈ℝᵈⁱⁿ, the adapter stores A∈ℝʳˣᵈⁱⁿ and B∈ℝᵈᵒᵘᵗˣʳ. With c=α/r, the output is W₀x+cB(Ax). Row-oriented code transposes the update to use Wrow=W₀,row+cAᵀBᵀ. `lora.project` computes the two small products and `lora.merged` builds the effective row weight. Associativity proves equivalence; P13 applies an absolute 10⁻¹² test. Since the columns of BA lie in the column span of B, its rank is at most r. Trainable size is r(din+dout), versus din·dout for the dense weight. An oversized rank can increase storage.

Let u=Ax. The differential of output with respect to its inputs is c(dB)u+cB(dA)x+W_eff dx. Pairing each term with upstream g gives gB=c g uᵀ, gA=c Bᵀg xᵀ, gx=W_effᵀg. Over all row tokens with upstream G, this gives `c * G.T @ (X @ A.T)`, `c * (G @ B).T @ X` and `G @ W.T + c*(G @ B) @ A`. At B=0 the base output is unchanged and gA vanishes. gB can still move if the latent input and upstream gradient are nonzero and do not cancel across tokens. For W₀=I, x=[1,2]ᵀ, A=[1,0], B=0, c=2, g=[3,−1]ᵀ, gB=[6,−2]ᵀ. One SGD step at η=.1 gives B=[−.6,.2]ᵀ and ΔW=[[-1.2,0],[.4,0]].

`with_adapters` makes independent copies, draws Gaussian A and initializes B to zero for every Q and V weight. `train` passes only adapter keys to Adam in the LoRA runs. Adam maintains exponential averages m,v of gradients and elementwise squared gradients. Starting at zero, the total weights of the first t terms are 1−β₁ᵗ and 1−β₂ᵗ. The update divides by those factors, then subtracts η m̂/(√v̂+ε). For an initial scalar gradient 2, the first corrected averages are 2 and 4, so the update is approximately −η. Full tuning updates all 4,021 weights. The runner asserts bitwise value preservation of LoRA base arrays, and P15 separately checks the bit pattern in a quadratic SGD fixture.

For the PDF scaling claim, differentiate with respect to the column effective weight using G. At B=0, gB=cGAᵀ and gA=0. After a simultaneous SGD step, A stays fixed and B becomes −ηcGAᵀ. Therefore ΔW₁=−ηc²GAᵀA. With G=1, η=.1 and c=1, A=[1] and A=[1;0] each give −.1. A=[1;1] gives −.2. Equal Gram matrices are sufficient for equality. With independent mean-zero variance σ² entries, each row contributes σ²I in expectation, so E[AᵀA]=rσ²I. Variance 1/r keeps the expected update matrix fixed. Individual realizations and their norms may differ. The lecturer should confirm the intended initialization condition in the anchor.

## Verification

`ops.differences` perturbs one scalar at a time, evaluates a fresh scalar loss on each side and restores the value. Taylor expansions have opposite first- and third-order terms and equal second-order terms. Dividing their difference by 2h gives the derivative plus O(h²). Very small h amplifies subtraction error. The fixtures use h=10⁻⁵ in float64. The relative criterion is ||g−gnum||/(||g||+||gnum||)<10⁻⁶. When the sum of norms is at most 10⁻¹⁰, use absolute norm error <10⁻¹⁰. P10 compares every parameter and the input to a separate single-sample forward oracle, with explicit dot products and log-add-exp. The tests also verify every tensor entry for 1–4 heads with and without adapters. P12 rejects a nonunit-c mutant even though its factors and shapes are valid.

## Spectral analysis

The columns of AB lie in the image of A, and the transpose argument bounds rank by rank(B). Thus rank(WQ WKᵀ)≤k and rank(X WQ WKᵀ Xᵀ/√k)≤min(k,rank X,T). Likewise rank(WV Oₕ)≤v. For k=1 the scores are an outer product. Softmax can raise rank because its entrywise exponential is nonlinear. In the two-token example above, det P=(e−1)/(2(1+e))>0. More generally Sᵢⱼ=i log tⱼ gives an exponential Vandermonde matrix. Its determinant is ∏ⱼ>ᵢ(tⱼ−tᵢ); row normalization rescales it by positive factors. Distinct nodes yield full exact rank, although close nodes can produce tiny singular values. Relative log-odds log(Pᵢⱼ/Pᵢ,T)=Sᵢⱼ−Sᵢ,T still obey the width bound. This gives a direct connection to the head-width expressivity result of Bhojanapalli et al. [ICML 2020 paper](https://proceedings.mlr.press/v119/bhojanapalli20a.html)

In `spectral.rank`, numerical rank counts singular values above max(shape)·ε·σmax. A matrix with SVD M=U diag(s)Vᵀ decomposes into orthogonal unit-Frobenius outer products. Keeping k terms leaves error √Σᵢ>ₖsᵢ². To see optimality, choose n−k orthonormal vectors in the null space of any competing rank-k matrix. The error squared dominates the sum of squared lengths of M applied to these vectors. The minimum over such subspaces is the sum of the smallest n−k eigenvalues of MᵀM by the variational trace bound. This is the singular-value tail, attained by truncation. For diag(4,3,1), rank one leaves √10 error and rank two captures 25/26 of squared energy. Effective rank instead uses pᵢ=sᵢ/Σs and exp(−Σpᵢlog pᵢ). Equal nonzero singular values give effective rank equal to their count. The zero convention is effective rank 0 and undefined energy in experiment output. P19 uses an explicitly labeled all-zero energy vector for zero target.

`nystrom` selects landmark rows and columns I and evaluates P[:,I] pinv(P[I,I]) P[I,:]. The inner cutoff is relative 10⁻¹². Rank is bounded by |I|. With all indices, P P⁺P=P up to cutoff and rounding. As a small example, with P=[[.8,.2],[.1,.9]] and I=[0], the approximation is [[.8,.2],[.1,.025]]. Its error is .875. The landmark identity holds at the selected entries for an invertible block. The approximation need not preserve row sums. Timing compares only the approximation on an already formed P.

`scripts.run_experiments.inspect` reports these spectra for every head and measures approximation error and elapsed time. The 16-token probe can reveal more directions than a training sequence of length 3. The update spectra come from subtracting the shared source weights from their dense target counterparts, separately for each Q and V. `teacher` computes A=Vᵣᵀ and B=Uᵣ diag(sᵣ/c), padded as needed. On identity input columns, the residual is exactly the Frobenius norm of the update error. For diag(4,2,0), rank one leaves error 2 and rank two gives zero. This equality is a property of attainable weights. Training behavior depends separately on optimization and frozen surrounding layers.

## Attention as a Markov matrix

P1=1 because its rows normalize. The induced infinity norm is 1, which upper-bounds eigenvalue modulus. Hence the spectral radius equals 1. For positive P, Perron–Frobenius supplies a unique positive stationary distribution π with πP=π and all other eigenvalue moduli below 1. Uniform P has rank one and singular values [1,0,…]. For equal diagonal logits D and zero off-diagonals, P=(1−a)I/(1+(T−1)a)+a11ᵀ/(1+(T−1)a), where a=e⁻ᴰ. The constant direction has singular value 1 and each orthogonal direction has singular value (1−a)/(1+(T−1)a). With large D this full-rank matrix has clustered singular values close to 1. The stationary-vector equation becomes ill-conditioned as the spectral gap closes. `spectral.stationary` therefore uses Grassmann–Taksar–Heyman elimination, which only adds, multiplies and divides nonnegative numbers. Symmetry and equal row totals of the unnormalized exponentials show that the exact answer is uniform, which checks the result. This reasoning addresses fixed P; the model constructs a new P from each input.

## How grading works

`tasks.generate` sets the numbered problem, seed, variant, public inputs and tolerances. Most fixtures use bounded uniform entries in [−.8,.8] and matrices with two to four columns. The point of varying these inputs is to test the formula rather than memorized numbers. `answers.answer` chooses the artefact calculation or a reference based on closed forms, scalar sums, known spectra or central differences. `checkers.check` validates shapes and finite real values before calculating residuals from the answer and named invariants from submitted arrays. Default error bound is 10⁻¹⁰+10⁻⁸ max|expected|, with special criteria for derivatives, integer outputs and merge equality. A score is the passing fraction of all evaluated records. All must pass. The runner fingerprints numerical inputs, checks diversity across ordinary seeds, runs the two named edges and writes individual results plus the CSV summary. The problem statements give the required keys and variant names.

## Worked solutions for the twenty problems

### P01 · Bilinear and logit rank

1. By entrywise multiplication, sum outer products of corresponding columns of WQ and WK to get M.
2. By associativity, compute S=XMXᵀ/√k. By the image-of-a-product theorem, each multiplication can only preserve or lower rank.
3. Apply the singular-value cutoff to both answers. For X=I and WQ=WK=[1,2]ᵀ, both matrices are [[1,2],[2,4]] and both ranks are 1.

### P02 · Rank after softmax

1. By the outer-product rule, Sᵢⱼ=i log tⱼ has rank at most one.
2. By exponential laws, form Vᵢⱼ=tⱼⁱ. Divide by row totals to obtain P. Use the Vandermonde determinant and determinant multiplicativity to get det P=∏ⱼ>ᵢ(tⱼ−tᵢ)/∏ᵢΣⱼVᵢⱼ.
3. By cancellation of denominators, log odds equal Sᵢⱼ−Sᵢ,T. For t=[1,2], P=[[½,½],[⅓,⅔]], det P=1/6 and the log odds are [0,−log 2]ᵀ.

### P03 · Stable row softmax

1. By exp(a+b)=exp(a)exp(b), divide numerator and denominator by exp(max Z) for each row.
2. By normalization, sums are one. Apply the same factoring after the shift so the added constant cancels.
3. For [1000,999], compute [1,e⁻¹]/(1+e⁻¹)≈[.731,.269]. Equal logits give 1/T in each column.

### P04 · Softmax Jacobian and reverse mode

1. Apply the quotient rule to obtain ∂pᵢ/∂zⱼ=pᵢ(δᵢⱼ−pⱼ).
2. Use the variance identity to prove J is PSD and use Σp=1 to get J1=0.
3. Use the chain rule to multiply Jᵀ by upstream. For p=(.5,.5), J=[[.25,−.25],[−.25,.25]], so upstream (2,6) gives (−1,1). Perturb each logit to verify both derivatives.

### P05 · Convex attention context

1. By the matrix multiplication definition, sum Cᵢ=ΣⱼPᵢⱼVⱼ.
2. By nonnegative weights summing to one, each component lies between the componentwise min and max.
3. Equal weights by definition produce the mean. For values 2 and 6, [.25,.75] yields 5 and uniform weights yield 4.

### P06 · Attention derivatives

1. Use the product rule on C=PV to get gP=GVᵀ, gV=PᵀG.
2. By the softmax quotient rule apply Jᵀ row-wise; use the product rule on S for gQ=gSK/√k and gK=gSᵀQ/√k.
3. By the projection product rule, multiply each projected gradient by Xᵀ to obtain its weight gradient. Sum gQWQᵀ+gKWKᵀ+gVWVᵀ for the input.
4. For X=0, P is uniform, V=0 and gS=0. The value weight gradient is 0, while gX=PᵀGWVᵀ generally survives. Central-difference each public tensor.

### P07 · Multi-head ordering

1. Partition the contracted index of the concatenated product by head. The distributive law yields ΣCₕWₕ.
2. By commutativity of addition, jointly permuting the terms leaves the result fixed. Frobenius submultiplicativity and the triangle inequality bound its norm by Σ||Cₕ||F||Wₕ||F.
3. For scalar blocks (2,3) and (4,5), both orders yield 23. Swapping only W gives 22.

### P08 · Residual MLP derivatives

1. Apply the product and broadcast rules to R=X+FW2+b2 for gW2=FᵀG and gb2=ΣG.
2. By the tanh chain rule, gZ=(G W2ᵀ)⊙(1−F²). The first affine map gives XᵀgZ and ΣgZ for its parameters.
3. By path addition, gX=G+gZW1ᵀ. For W2=0 it is G exactly; gW2 can still be nonzero. Check all entries by perturbing the paired residual objective.

### P09 · Cross-entropy

1. By log rules, compute log Σ exp(zⱼ−m)−(zᵧ−m), then take the arithmetic mean.
2. By the chain rule for log and exp, the derivative is (p−one_hot(y))/N. Each row sum is zero by normalization.
3. By factoring exp of a constant, any row shift cancels. For two equal logits and one example with y=0, loss=log 2 and G=(−.5,.5).

### P10 · Complete model derivatives

1. Apply the forward equations of the guide to get the mean loss.
2. Use the classifier chain rule to seed the final token gradient. Apply the MLP residual rule, then the block product rule, then the head derivatives of P06. Use P12 wherever adapters appear.
3. Add the direct input path and head paths. For T=1, p=[1] and J=[0], so every Q/K gradient is zero, but the value route can contribute.
4. Verify each entry with the scalar forward oracle and Taylor's central-difference formula. Adding the same logit to each class is invisible to cross-entropy, which forces each row of gWc and all of gbc to sum to zero.

### P11 · Adapter size and zero initialization

1. By the zero-product rule, cBA=0. By the additive identity, output=XW.
2. By the product chain rule, gA=cBᵀGcol=0 and gB=cGᵀ(XAᵀ). A nonzero B gradient is possible without an initial output change.
3. Count r·din entries in A and dout·r entries in B. For one unit input and upstream with scalar A=1 and c=2, gB=2 while gA=0.

### P12 · LoRA derivatives

1. By the product rule on BAx, separate dB, dA and dx contributions to the output differential.
2. By the Frobenius pairing get gB=cGᵀXAᵀ, gA=c(GB)ᵀX and gX=G(Wᵀ+cBA).
3. By rescaling A by t and B by 1/t, the product stays fixed; differentiating at t=1 gives ⟨gA,A⟩=⟨gB,B⟩. For scalar A=2,B=3,x=1,c=2,g=1, gA=6 and gB=4. A missing c halves both.

### P13 · Merge equivalence and FLOPs

1. By associativity and distributivity, X(W+cAᵀBᵀ)=XW+c(XAᵀ)Bᵀ.
2. A length-n scalar dot uses n multiplies and n−1 additions. Dense cost D=dout(2din−1), extra cost F=r(2din−1)+dout(2r−1)+2dout, premerge M=dout·din(2r+1).
3. By solving M+ND<N(D+F), the crossover is floor(M/F)+1. With din=3,dout=2,r=1, D=10,F=11,M=18 and the first cheaper repetition is 2.

### P14 · First SGD step

1. At B=0 use the chain rule to obtain gB=cGAᵀ and gA=0.
2. Substitute the SGD rule into cB′A′ to get −ηc²GAᵀA. Appending a row u changes it by −ηc²Guuᵀ by block multiplication.
3. With c=1,η=.1,G=1, A=[1] gives −.1, A2=[1;0] stays −.1 and A2=[1;1] gives −.2. By linearity of expectation the update matrix mean scales as rσ² at fixed c and G for iid variance σ².

### P15 · Frozen parameters

1. By differentiation of the squared Frobenius norm, gA=A−Y. Apply the explicit parameter filter to leave W identical.
2. By substitution, A′−Y=(1−η)(A−Y), so new loss is (1−η)² times old loss and decreases for 0<η<2 unless already zero.
3. With scalar A=2,Y=0,η=.3 the new A is 1.4 and loss is .98.

### P16 · Eckart–Young and effective rank

1. By orthogonality M=(U diag(s))Vᵀ already has the given singular values. Reconstruct M with all components.
2. By Eckart–Young, keep k terms and report √Σᵢ>ₖsᵢ² as the residual. Orthogonality also evaluates it directly.
3. Use p=s/Σs over positives and evaluate exp(−Σp log p). A positive scaling cancels in normalization. For diag(4,3,1) at k=2, the tail is 1 and the effective rank is exp(−[.5 log .5+.375 log .375+.125 log .125])≈2.65.

### P17 · Attention approximation

1. Use row normalization of exponentials for P. With I the chosen landmarks, form blocks C=P[:,I], L=P[I,I], R=P[I,:]. The landmark approximation is CL⁺R.
2. By the product rank bound its rank is at most K. By Eckart–Young, compute the singular tail and verify the actual Frobenius residual is at least that tail.
3. For P=[[.8,.2],[.1,.9]], I=[0], N=[[.8,.2],[.1,.025]] and error=.875. Uniform P is recovered even with a singular nonempty landmark block.

### P18 · Value-output map

1. By contracting the shared value index, M=WV O=ΣⱼWV[:,j] O[j,:]. Thus rank M≤dv by the product bound.
2. By associativity, applying the projections around the attention operation gives Y=P(XM). Compute singular values by SVD.
3. For WV=[1,2]ᵀ and O=[3,4], M=[[3,4],[6,8]], with singular values [5√5,0] by the outer-product norm identity.

### P19 · Intrinsic rank and exact teacher

1. By the SVD construction, choose A from the first K rows of Vᵀ and B from the first K columns of U scaled by sᵢ/c. Their product is the truncated update.
2. By Eckart–Young the error on identity inputs equals the singular tail. By nonnegative squares, energy Σᵢ≤ᵣsᵢ²/Σᵢsᵢ² is monotone.
3. For diag(4,2,0), rank one captures 16/20 and leaves error 2. Rank two captures all and gives error zero. This construction proves representability.

### P20 · Markov attention

1. By row softmax, P1=1. The induced infinity norm gives |λ|≤1, so the spectral radius is 1.
2. Solve πP=π with Σπ=1 using the unique stationary vector from positivity. Compute it with Grassmann–Taksar–Heyman elimination, which removes one state at a time without subtractions. For symmetric P, column sums are one and uniform π is exact.
3. Compute singular values by SVD and apply the numerical cutoff. For two symmetric diagonal-favoring rows (.99,.01) and (.01,.99), the orthogonal constant/difference vectors have singular values 1 and .98, hence rank two. Uniform rows instead give 1 and 0.


