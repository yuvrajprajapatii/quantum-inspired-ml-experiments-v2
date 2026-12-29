# Improvement log

This log links to the defects in [the original implementation at 1cb47ff](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/tree/1cb47ff91ccce2063b95af43c74897f31ee84def). See the [README](../README.md#verified-benchmarks) for the revised benchmarks and [tests](../tests) for regression coverage.

## Changes

Links point to the original lines. P0 findings can invalidate outputs or stop a run. P1 findings affect the interpretation or repeatability of a result. P2 covers maintenance.

### P0 · Correctness

| ID and source | Observed problem | Change and verification |
| --- | --- | --- |
| 01 · [Hybrid preprocessing](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/simplified_quantum_inspired_ml.py#L144-L193) | Sample selection standardized training rows. Prediction skipped that scaler, including before optional reduction. | Retain the fitted sampler, run its scaler at prediction and reuse the reducer in order. Test both branches against explicit transforms. |
| 02 · [Training row indices](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/simplified_quantum_inspired_ml.py#L51-L72) | Applying training index 55 to a 36-row batch raised an IndexError. The draw could also omit a rare class, making probability columns incompatible. | Sample paired rows only in fit_resample. Transform preserves the input row count. Reserve one row per class, check column order and reject impossible sample sizes. |
| 03 · [Search threshold](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/amplitude_amplification_search.py#L96-L128) | After updating the best value, the code required an existing value to be strictly greater than that best. No deterministic candidate qualified. | Select elites by score rank, explore new points and reflect boundary crossings. At 20 points × 6 steps, the old implementation made 240 calls on 20 distinct points. The revision visited 120 distinct points in 120 calls. |
| 04 · [Reducer padding and state](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/quantum_inspired_dimensionality_reduction.py#L85-L121) | The 18→2 case allocated negative padding. The 15→3 case reshaped five entries into six. Small tail groups skipped bookkeeping, breaking 13→6. | Cache one projection per group. Padding exists only while fitting a basis. Tests exercise all three modes, prime widths, constant columns and one-row batches. |
| 05 · [Reducer objective](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/quantum_inspired_dimensionality_reduction.py#L123-L186) | Decomposing the mean of standardized inputs mostly learns rounding noise. Requesting 3 coordinates from 12 columns returned 12. | Use training variation across both matrix axes, select coordinates by variance and allocate exactly the requested width. Verify the saved output width and transformed shape. |
| 06 · [Enhanced scoring](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/enhanced_tensor_network_classifier.py#L112-L155) | The score ignored the decomposition. Broad exceptions and silent truncation could hide mistakes. | Approximate each class mean with tensor-train SVD, reconstruct once and use those prototypes in the score. Tests show changing rank changes probabilities. The benchmark disables fallback. |
| 07 · [TNC v1 refit](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/tensor_network_classifier_v1.py#L157-L209) | Fitting a second time with labels 5, 6 and 7 still produced 0, 1 and 2 in a probe. | Replace the entire centroid set on fit and map the batch argmax through the current classes. |

### P1 · Methods and evaluation

| ID and source | Issue | Implemented change |
| --- | --- | --- |
| 08 · [MPS placeholder](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/tensor_network_classifier_v1.py#L111-L140) | Averaging and flattening implemented cosine centroids. Bond dimensions 1 and 32 gave identical outputs. | Use padded tensor shapes and a real rank cap. Keep a dense control via bond_dim=None. Test full-rank reconstruction and rank-one error. |
| 09 · [Forest calls](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/enhanced_tensor_network_classifier.py#L228-L272) | Each row made a separate forest call. Catch-all prediction fallback could obscure the model used. | Compute matrix scores and one batched forest call. An optional, visible fallback handles only SVD convergence failures at fit time. |
| 10 · [Random projection](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/simplified_quantum_inspired_ml.py#L85-L120) | Asking for 50 components with 13 inputs failed in matrix multiplication. Multiplying by cosines shrank column norms. | Validate width and use QR plus real plane rotations. Tests verify orthonormal columns for odd and even widths. |
| 11 · [Search comparison](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/amplitude_amplification_search.py#L164-L197) | An entire population step was compared with one random draw. The reported theoretical advantage followed from the chosen iteration counts. | Match function calls, seeds and initial points. Record actual evaluation counts. Remove the theoretical speedup field. |
| 12 · [Dataset handling](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/algorithms/simplified_quantum_inspired_ml.py#L208-L215) | Missing NPZ files stopped the original benchmark before even running Wine. | Offer Wine, Digits and seeded synthetic data offline. Accept an explicit numeric NPZ with X and y and disable pickle loading. |
| 13 · [Evaluation](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/scripts/run_experiments.py#L28-L90) | A single split compared only v1 and RF100. Model errors could produce a partial success. SVM scaling and forest size were uncontrolled elsewhere. | Evaluate all 15 configurations on identical stratified splits. Log seeds, indices, scores, timings and data fingerprint. Model errors fail the run. |

### P2 · Engineering

| ID and source | Implemented change |
| --- | --- |
| 14 · [Tensor utilities](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/src/core/tensor_operations.py#L37-L110) | Reject invalid ranks and counts before slicing or indexing. Validate finite SVD input, return conjugate-correct right vectors and support one inferred reshape dimension. Remove root logger configuration. |
| 15 · [Dependencies](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/requirements.txt) and [tests](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/tests/__init__.py) | Pin the five tested packages. NumPy handles tensor operations. Use local random generators, estimator input checks and 27 discoverable tests. Remove notebook and plotting packages from the runtime. |

## Historical benchmark audit

The [archived numbers](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/tree/1cb47ff91ccce2063b95af43c74897f31ee84def/results/metrics) form a separate record. The audit script checks those files without retraining models.

| Check | Finding |
| --- | --- |
| Raw scores vs report | All 54 means and population standard deviations agreed. The CSV disagrees beyond its displayed precision on 15 of 18 timing means. It may contain a separate run. |
| Holdout speed ratio | The archived v1 timing ratio is 43.76×. The historical README summary gives 71×. Neither value is a portable speed estimate. |
| Synthetic p-value | Recomputing the archived paired accuracy test gives 0.014312, which agrees with the JSON. The historical README gives 0.0043. The accuracy test does not test training speed. Overlapping folds complicate inference. |
| Fold count | The 15 Wine scores fit a repeating 60, 59, 59 test-size pattern. A single 15-fold split of 178 rows gives test sizes 11 or 12, inconsistent with these scores. Three folds repeated five times is plausible. Original split indices are absent. |
| Dataset identity | The archived “mnist” scores fit repeating denominators of 334, 333 and 333. This cannot establish the source dataset. The two original NPZ archives and their generation code are absent. No historical MNIST result was reproduced. |
| Scaling and inference | Three datasets with different sample counts and distributions cannot isolate scaling with feature width. The synthetic JSON mean prediction time for Enhanced TNC is 30.15 ms, above the historical README's claimed 20 ms threshold. |

Run `python -m scripts.audit_metrics` from the repository root to repeat the [numerical checks](../results/verified/archive_check.json). The original TensorLy-dependent modules were reviewed in source and through isolated NumPy paths. Full validation used the revised NumPy implementations.

## Reproduce the original scaling diagnosis

On the original Wine holdout, restoring the training scaler for the sampled branch raised correct predictions from 14 to 35 out of 36 with the fitted forests fixed. This isolates a preprocessing bug on one split. See the repeated experiments for generalization estimates.

Run this snippet in the **original checkout**. The two predictions reuse exactly the same fitted forests and labels. The original sampler standardized all training rows before selecting its subset, so a scaler fitted on the same training matrix reproduces its statistics.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.algorithms.simplified_quantum_inspired_ml import HybridQuantumClassifier

X, T, y, t = train_test_split(*load_wine(return_X_y=True), test_size=0.2, random_state=42)
model = HybridQuantumClassifier().fit(X, y)
sampled = model.qi_model_.predict_proba(StandardScaler().fit(X).transform(T))
raw = model.classical_model_.predict_proba(T)
w = model.classical_weight
fixed = model.classes_[((1 - w) * sampled + w * raw).argmax(axis=1)]
print((model.predict(T) == t).sum(), (fixed == t).sum(), len(t))
```
