"""Cross-check the original repository's archived numerical artifacts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel


def smallest_denominator(scores, limit=5000):
    """A consistency check for integer hit counts. Does not identify the actual split."""
    for size in range(1, limit + 1):
        if all(abs(value * size - round(value * size)) < 1e-8 for value in scores):
            return size
    return None


def inspect_archive(directory):
    path = Path(directory)
    raw = json.loads((path / "statistical_validation_results.json").read_text(encoding="utf-8"))
    report = json.loads((path / "statistical_report.json").read_text(encoding="utf-8"))
    single = json.loads((path / "experiment_results.json").read_text(encoding="utf-8"))
    with (path / "algorithm_comparison_table.csv").open(encoding="utf-8", newline="") as f:
        table = {(row["Dataset"], row["Method"]): row for row in csv.DictReader(f)}
    fields = [("accuracies", "accuracy", "Accuracy"), ("fit_times", "fit_time", "Training_Time"),
              ("predict_times", "predict_time", "Predict_Time")]
    output = {"holdout_fit_ratio": single["tensor_network_classifier"]["speedup_vs_rf"],
              "summary_fields_checked": 0, "summary_disagreements": [], "datasets": {}}
    for name, methods in raw.items():
        csv_disagreements = []
        for method, samples in methods.items():
            row = table[name, "Quantum-Inspired" if method == "Enhanced_TNC" else method]
            summary = report["summary"][name][method]
            for source, key, field in fields:
                for prefix, stat in (("mean", np.mean), ("std", np.std)):
                    computed = stat(samples[source])
                    saved = summary[f"{prefix}_{key}"]
                    output["summary_fields_checked"] += 1
                    if not np.isclose(computed, saved, rtol=1e-10, atol=1e-12):
                        output["summary_disagreements"].append([name, method, key, prefix])
                csv_mean = float(row[field].split("±")[0])
                if abs(csv_mean - np.mean(samples[source])) > 0.00050001:
                    csv_disagreements.append([method, field])
        tnc, rf = methods["Enhanced_TNC"], methods["RandomForest"]
        # Recalculate the historical test only for provenance. Overlapping training
        # sets invalidate the usual independence assumption for fold differences.
        p = ttest_rel(tnc["accuracies"], rf["accuracies"]).pvalue
        denominators = [
            smallest_denominator([v for m in methods.values() for v in m["accuracies"][i::3]])
            for i in range(3)
        ]
        output["datasets"][name] = dict(
            runs=len(tnc["accuracies"]), minimum_counts_if_three_folds=denominators,
            archived_p=report["statistical_tests"][name]["Enhanced_TNC_vs_RandomForest"]["t_pvalue"],
            recalculated_p=float(p), fit_ratio=float(np.mean(rf["fit_times"]) / np.mean(tnc["fit_times"])),
            csv_mean_disagreements=csv_disagreements,
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/metrics"))
    args = parser.parse_args()
    print(json.dumps(inspect_archive(args.directory), indent=2, allow_nan=False))
