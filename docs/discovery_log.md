# Discovery log

## 1. Reading the assignment

The PDF states that fixed α/r gives an unchanged first update when r changes. I tested the claim by substituting one simultaneous SGD step at B=0. The result retained AᵀA. The deterministic control then returned −0.1 at r=1, −0.1 after appending a zero row, and −0.2 after appending a unit row with the same c. The equality uses a fixed Gram action GAᵀA. The lecturer should clarify the intended assumption.

## 2. First checker run

The expected result was 1,040 passes. The run returned 1,039. In P20, a generic linear solve missed the uniform stationary vector by 5.60×10⁻⁵ although the stationarity residual was about 10⁻¹⁶. A direct equality test on the rounded probability matrix also failed because summing equal multisets in different orders can round differently. The first fix recognized symmetric logits with permutation-equivalent rows, whose stationary distribution is uniform. The final code uses Grassmann–Taksar–Heyman elimination (`spectral.stationary`). It has no subtractions, so it needs no special case, and it returns the uniform vector exactly on this instance.

A reference sweep separately exposed an extra numerical singular direction in P14 at seed 15 when the Gram-product order rounded differently. The identity bounds exact rank. The checker now compares the tail directly to a documented scaled 10⁻¹² tolerance, and both evaluation orders pass. A later review found that the check could not fail for r≥2, because the update was only 2×3. The fixture now uses a 4×5 update, so the bound rank≤r can fail for every r used (1 to 3), and a unit test confirms it.

## 3. Approximation

A larger landmark budget might seem likely to improve the landmark approximation. In the full run at seed 7, source head 0 on 16 tokens, the error moved from 1.248 at k=1 to 1.520 at k=4 before reaching .472 at k=8. The SVD error fell monotonically from .562 to .034 over the same range. The landmark formula can amplify weak directions of its inner block. This experiment compared fixed first-index landmarks and did not isolate landmark selection from block conditioning.

## 4. Adaptation and generalization

Averaged over projections and seeds, rank four captured about 98.8% of the dense Q/V update energy. This average hides two different cases. The query update has rank one, because only the query token, whose features never change, contributes to its gradient. The value update has rank 8, and rank four captures 97.5% of its energy. The proof is in Section 5.4 of the report. Rank four also reached 100% training accuracy in all three seeds. Mean held-out test accuracy was 8.3%, equal to the mean for the other LoRA ranks. Dense tuning reached 0% test accuracy. Each test set has only four pairs, so one correct prediction shifts accuracy by 25 percentage points. These observations support an energy-compression result for this setup. They do not establish a useful rank for unseen pairs.

## 5. Cross-domain explanation

The P20 dead end has a Markov-chain interpretation. Since P1=1 and ||P||∞=1, the spectral radius is one. Positivity gives a unique stationary distribution, but a small gap makes recovering that distribution from a finite precision linear system sensitive. The near-identity fixture keeps full rank with clustered singular values, while uniform attention has rank one. For the weight updates, the same Eckart–Young theorem gives the optimal linear snapshot reconstruction used in proper orthogonal decomposition. Here the columns represent weight-update directions and the energy is squared Frobenius norm.

