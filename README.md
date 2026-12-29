# Quantum-Inspired Machine Learning Experiments

Does a low-rank tensor approximation improve a classical classifier? This project compares tensor-train prototypes with dense class means, random forests and support vector machines. It also tests grouped dimensionality reduction and bounded population search. All experiments run on a CPU.

[Visualizations](#visualizations) · [Run the experiments](#run-from-the-project-root) · [Full metrics](results/verified/summary.csv) · [Improvement log](docs/improvement-log.md) · [Python example](#use-the-code)

## Verified benchmarks

**The rank-two approximation had little effect on hybrid accuracy.** With the forest, feature map and validation folds held fixed, replacing dense prototypes with rank-two approximations changed mean accuracy by +0.23 percentage points on Wine, −0.10 on Digits and −0.24 on the synthetic dataset.

### Classification

The table shows mean accuracy ± sample standard deviation in percentage points. Each entry summarizes 15 held-out scores from five repeats of stratified three-fold cross-validation. All 15 configurations used the same splits per dataset, for **675 fits** in total. Bold marks the highest mean in each column.

| Model | [Wine](results/verified/wine.json) | [Digits](results/verified/digits.json) | [Synthetic 2,000D](results/verified/synthetic_2000d.json) |
| --- | ---: | ---: | ---: |
| SVM, standardized | **98.32% ± 1.41** | 98.03% ± 0.61 | 69.24% ± 2.45 |
| SVM, raw | 67.88% ± 3.73 | **98.59% ± 0.31** | **87.58% ± 1.00** |
| Random forest, 100 trees | 97.53% ± 1.79 | 97.22% ± 0.63 | 67.42% ± 2.78 |
| Random forest, 10 trees, depth 5 | 95.73% ± 2.01 | 89.40% ± 1.47 | 57.86% ± 3.32 |
| Mapped forest, 10 trees, depth 5 | 96.18% ± 1.74 | 89.20% ± 1.78 | 59.22% ± 2.43 |
| Hybrid with dense prototypes | 96.51% ± 1.98 | 89.43% ± 1.80 | 59.88% ± 2.50 |
| Hybrid with rank-two prototypes | 96.74% ± 1.97 | 89.33% ± 1.80 | 59.64% ± 2.33 |
| Dense prototypes alone, mapped inputs | 91.56% ± 4.06 | 86.89% ± 1.54 | 64.80% ± 1.47 |
| Rank-two prototypes alone, mapped inputs | 87.64% ± 3.61 | 82.28% ± 1.45 | 62.50% ± 2.32 |
| Cosine centroids, raw | 67.77% ± 6.06 | 90.07% ± 1.09 | 70.02% ± 2.19 |
| Cosine centroids, standardized | 93.60% ± 3.67 | 87.86% ± 1.29 | 68.48% ± 2.29 |
| TNC v1, rank two, standardized | 93.70% ± 3.53 | 86.07% ± 1.15 | 71.92% ± 2.37 |
| Two-forest hybrid | 96.40% ± 2.83 | 92.21% ± 1.11 | 52.46% ± 3.27 |
| PCA + 50 trees | 96.18% ± 2.26 | 94.98% ± 0.85 | 58.96% ± 3.06 |
| Grouped reduction (QIDR) + 50 trees | 94.93% ± 4.05 | 95.45% ± 0.86 | 51.28% ± 2.73 |

Wine has 178 rows and 13 features. Digits has 1,797 rows and 64 features. The synthetic classification problem has 1,000 rows and 2,000 features. The original MNIST and synthetic archives are absent from the repository. The Digits and generated synthetic runs are separate experiments.

### What accounts for training time?

The two hybrids use the same 10-tree, depth-five forest and mapped inputs. They combine 70% forest probabilities with 30% prototype scores. The mapped forest alone isolates the cost of that forest and its preprocessing. Values are mean fit times in milliseconds, including preprocessing.

| Model | Wine | Digits | Synthetic 2,000D |
| --- | ---: | ---: | ---: |
| Mapped forest, 10 trees, depth 5 | 24.24 | 87.52 | 321.90 |
| Hybrid with dense prototypes | 26.27 | 91.52 | 338.05 |
| Hybrid with rank-two prototypes | 24.16 | 90.99 | 326.05 |
| Random forest, 100 trees | 212.56 | 514.37 | 2,727.50 |

The small mapped forest alone achieved nearly the same fit times as the rank-two hybrid. The gap to the 100-tree forest therefore provides little evidence for a speedup from tensor approximation. Times depend on the machine. The [CSV](results/verified/summary.csv) includes balanced accuracy and prediction times for entire test batches.

### Bounded optimization

Both methods started with the same initial points and spent 1,200 objective evaluations per trial. These are mean best scores over five seeds (42–46) in ten dimensions with bounds [−5, 5]. The search maximizes the negative of each function, so higher is better and zero is optimal.

| Objective | Population search | Random search |
| --- | ---: | ---: |
| Sphere | −0.89 | −18.11 |
| Rastrigin | −24.45 | −84.66 |
| Rosenbrock | −214.95 | −6,917.32 |

See [all search trials](results/verified/search.json). These results describe performance at one evaluation budget. They do not establish a general complexity bound or quantum advantage.

### Reproducibility

The classification runs used seed 42, a single numerical thread and preprocessing fitted separately within each training fold. The linked JSON files contain split indices, dataset fingerprints, estimator seeds, timings and scores. Fold means are unweighted. Overlapping training sets make these descriptive comparisons.

The recorded environment was Linux x86-64 with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Install the [pinned dependencies](requirements.txt) to reproduce the runs. The test suite covers all model families and the benchmark runner.

## Visualizations

These figures use the [verified classification runs](results/verified/summary.csv) and [search trials](results/verified/search.json). The original figures are in the [historical gallery](#historical-figures).

### Classification accuracy

![Mean accuracy for 15 models. The standardized SVM leads on Wine at 98.32%. The raw SVM leads on Digits at 98.59% and synthetic data at 87.58%.](results/verified/figures/classification-accuracy.png)

Standardization changed the SVM's mean accuracy from 67.88% to 98.32% on Wine. On the synthetic dataset the raw SVM scored higher, so the benchmark retains both versions.

### Accuracy versus training time

![Accuracy against mean fit time on a logarithmic scale. The rank-two hybrid trains faster than the 100-tree forest on all three datasets, with lower accuracy.](results/verified/figures/accuracy-vs-time.png)

Each point represents one model. On Digits, the raw SVM reached 98.59% with a mean fit time of 37.80 ms. The rank-two hybrid reached 89.33% in 90.99 ms.

### Fit and prediction times

![Mean fit and batch prediction times for the mapped forest, dense hybrid, rank-two hybrid and 100-tree forest, grouped by dataset.](results/verified/figures/fit-and-predict.png)

The 100-tree forest took longer to fit on synthetic data, yet it predicted a full test batch in 16.63 ms compared with 45.43 ms for the rank-two hybrid. Each timing column has its own scale within each dataset.

### Effect of the tensor rank

![Paired fold results for rank-two versus dense prototypes. Rank two wins 2 of 15 folds on Wine, 3 on Digits and 3 on synthetic data.](results/verified/figures/rank-effect.png)

The two hybrids tied on 12 of the 15 Wine folds. Each symbol shows the direction of the accuracy change on a matched fold. The right column shows the mean change in percentage points.

### Search quality

![At 1,200 evaluations per method, population search achieved a mean best score closer to zero than random search on all three objectives.](results/verified/figures/search-quality.png)

The same five seeds were used for both methods. Each objective has its own scale because the scores span several orders of magnitude.

<details>
<summary>Regenerate the five benchmark figures</summary>

Run these commands from the repository root in the project environment. Matplotlib is only needed for plotting.

```bash
python -m pip install matplotlib==3.10.8
python -m scripts.plot_benchmarks
```

The [plotting script](scripts/plot_benchmarks.py) checks the fold scores and timing means in the saved JSON files before writing PNGs to [results/verified/figures](results/verified/figures). It does not retrain models or change the benchmark data.

</details>

### Historical figures

<details>
<summary>View the five original figures from the earlier experiments</summary>

These plots and the comparison table come from the [original experiments](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/tree/1cb47ff91ccce2063b95af43c74897f31ee84def/results). They use different runs and include a dataset labeled MNIST. The [historical audit](docs/improvement-log.md#historical-benchmark-audit) explains the timing discrepancies and limits of the significance and scaling claims. Use the verified figures above for the current code.

#### Original scaling analysis

![Historical log-log training time plot for the quantum-inspired classifier and random forest.](results/figures/figure4_scaling.png)

#### Original dimensionality comparison

![Historical accuracy and training time plotted against the feature count.](results/figures/dimensionality_scaling.png)

#### Original speed and accuracy comparison

![Historical scatter plot comparing training time and accuracy for three model families.](results/figures/speed_accuracy_tradeoff.png)

#### Original statistical significance heatmaps

![Historical significance categories for Wine, the dataset labeled MNIST and synthetic data.](results/figures/statistical_significance_heatmap.png)

#### Original algorithm comparison table

![Historical table of mean accuracy, training time and prediction time.](results/figures/algorithm_comparison_table.png)

</details>

## Run from the project root

The tested environment uses CPython 3.12. The examples below work in Windows PowerShell without activating the virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m scripts.run_experiments --dataset wine --splits 3 --repeats 5
.\.venv\Scripts\python.exe -m scripts.run_search
```

For Linux and macOS, use these commands.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python -m scripts.run_experiments --dataset wine --splits 3 --repeats 5
.venv/bin/python -m scripts.run_search
```

To reproduce the classification results, use the virtual environment's Python for these commands. The three built-in datasets work offline after installation.

```bash
python -m scripts.run_experiments --dataset wine --repeats 5
python -m scripts.run_experiments --dataset digits --repeats 5
python -m scripts.run_experiments --dataset synthetic_2000d --repeats 5
```

The synthetic generator uses 40 informative and 10 redundant features. To run your own dataset, pass `--dataset path/to/data.npz` with numeric 2D `X` and 1D `y`. Pickle loading is disabled.

Each classification run writes a separate file under `results/runs/` by dataset, fold count, repeats and seed. The same settings replace that output, so use `--output path.json` to keep another copy. Logs include the data fingerprint, environment, per-split indices, estimator seeds, accuracy, balanced accuracy and separate fit and batch prediction durations. Standard deviations use the sample convention. The default is one repeat of three folds, with seed 42. Specify five repeats for 15 evaluations per model.

## Interpret the comparisons

| Question | Compare |
| --- | --- |
| Does feature scaling help? | `svm_raw` vs `svm_scaled`, or `centroid_raw` vs `centroid_scaled` |
| Does the feature map help this small forest? | `rf10_depth5` vs `phase_rf10` |
| Does a prototype vote help? | `phase_rf10` vs `enhanced_dense` |
| Does rank truncation help the hybrid? | `enhanced_dense` vs `enhanced_tt2` |
| What do prototypes do on their own? | `phase_dense_only` vs `phase_tt2_only` |
| How does a rank cap affect v1? | `centroid_scaled` vs `tnc_v1_scaled_rank2` |
| How does grouped reduction compare with PCA? | `qidr_rf50` vs `pca_rf50` at identical widths |
| How do the larger forest and two-forest hybrid perform? | `rf100` and `hybrid_qi` |

Each dense or tensor prototype represents one class mean. A rank cap of two is explicit in this benchmark so the approximation has an opportunity to change the prototypes. With a sufficiently large rank, TT-SVD reconstructs the original mean. Dense reconstruction occurs once at fit time. Inference stores and scores dense vectors.

## Use the code

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from src.algorithms.enhanced_tensor_network_classifier import EnhancedTensorNetworkClassifier
from src.algorithms.quantum_inspired_dimensionality_reduction import QuantumInspiredDimensionalityReduction

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = EnhancedTensorNetworkClassifier(bond_dimension=2, classical_fallback=False)
model.fit(X_train, y_train)
print(f"Held-out accuracy {model.score(X_test, y_test):.1%}")

reduce = QuantumInspiredDimensionalityReduction(n_components=6)
train_features = reduce.fit_transform(X_train)
test_features = reduce.transform(X_test)
assert train_features.shape[1] == test_features.shape[1] == 6
```

## Migration and historical results

- Existing estimator class names and constructor parameters remain. Retrain old models before use. The prototype, grouping, sampling and projection procedures changed.
- The sampler's `fit_resample(X, y)` returns paired standardized training rows and labels. Its `transform(X)` scales every new row. Use the built-in hybrid to manage this in validation. The compatibility `fit_transform` returns a tuple and cannot be used as a regular sklearn pipeline step.
- Request a positive reduction width within the input width. Set `n_components=None` in the grouped reducer to use `compression_ratio`. Optional PCA in the enhanced classifier requires a width no larger than either training dimension.
- The search result now reports actual `evaluations`. The historical theoretical speedup field was removed. Standalone demonstrations have moved to the scripts above.
- The [historical README](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/blob/1cb47ff91ccce2063b95af43c74897f31ee84def/README.md) and [archived results](https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2/tree/1cb47ff91ccce2063b95af43c74897f31ee84def/results) belong to an earlier experiment. Run `python -m scripts.audit_metrics` to cross-check the four files in `results/metrics` against the [archive audit](results/verified/archive_check.json).
- Report each dataset separately. Fold averages are descriptive. Comparing training times across forest sizes cannot establish a tensor speed advantage or a computational complexity bound.

## License and attribution

[MIT License](LICENSE). Original research and implementation by Yuvraj Prajapati, 2025. [Project website](https://www.yuvrajprajapati.com/)

```bibtex
@software{quantum-inspired-ml-2025,
  title={Quantum-Inspired Machine Learning Experiments},
  author={Yuvraj Prajapati},
  year={2025},
  url={https://github.com/yuvrajprajapatii/quantum-inspired-ml-experiments-v2}
}
```
