# Individual defense preparation

Prepare a two-minute walkthrough of your actual contribution using a source file, one equation and a measured verification result. The split of the problems is in Section 6 of the report.

| Question | What to derive aloud |
|---|---|
| Why does `swapaxes(-1,-2)` appear in the head? | Keep N unchanged and transpose the T and k axes of K. QKᵀ produces N×T×T. |
| Why can P have full rank? | Compute the 2×2 determinant. Explain the entrywise exponential, row rescaling and constrained log odds. |
| Why zero row sums for gS? | Shift invariance gives a null direction. Derive J1=0 and use symmetry. |
| Why does the input still have a gradient at X=0? | V is zero but dV=dX WV can be nonzero. The value and residual routes can survive. |
| Where is averaging done? | Once in cross-entropy. Shared gradients sum over batch and tokens. |
| Why initialize B at zero and A Gaussian? | Output is exactly the base at step zero. A can excite the B derivative. Both zero stops either factor moving. |
| Where does c² come from? | The B gradient contributes one c, the effective update multiplies by the other. State the Gram condition. |
| How did you detect the omitted factor? | Nonunit c and an independent forward-only central difference. Explain why c=1 hides the defect. |
| Why does the teacher prove exact representability? | Construct its factors from the nonzero singular directions and choose r at least the target rank. |
| Why is singular energy separate from accuracy? | It measures one dense trajectory's weights. The LoRA objective varies factorized parameters with other weights frozen. Discuss the actual held-out numbers. |
| Why is the SVD tail optimal? | Restrict the residual to a competitor's null space and apply the variational trace bound. |
| Why did the Markov solve have a tiny residual but inaccurate π? | Eigenvalues near 1 leave small gaps in Pᵀ−I. Derive uniform π from equal column totals. Explain why elimination without subtractions avoids the loss. |
| What evidence satisfies R8? | Show the command, 20 summary rows, 50 distinct ordinary inputs and two variants apiece, and nonzero exit on failure. |

Hand calculation practice. Work the four examples S=[[0,0],[0,1]], B=0 with c=2, diag(4,2,0), and nearly identity P. Then locate their code paths and explain what would fail if an axis, transpose or scaling factor changed.

