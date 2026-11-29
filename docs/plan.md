# Implementation plan
1. Verify the existing Python 3.10.4 environment and pin NumPy.
2. Build batched attention, residual MLP and manual derivatives. Verify every tiny-model parameter and input with central differences.
3. Add frozen Q/V LoRA, spectral analysis and a seeded source-to-target rank sweep.
4. Consolidate bilinear/logit rank, Jacobian/backward, adapter size/zero initialization, and SVD/effective rank into four combined problems. Keep 20 problems and all eight PDF anchors.
5. Check R1–R6 on 50 distinct ordinary fixtures and two adversarial variants per problem. Run mutations, record R7 discoveries, and verify R8 with the all-instance command.
6. Run smoke and full experiments on CPU, keep measured results and audit PDF Sections 1–4. Prepare the report, presentation and individual defense guide.

