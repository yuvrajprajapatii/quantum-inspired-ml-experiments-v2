"""Render README figures from the saved benchmark runs, without retraining.

Optional plotting dependency: matplotlib==3.10.8
Run from the project root with python -m scripts.plot_benchmarks.
"""
import json
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "results" / "verified"
OUTPUT = DATA / "figures"
DATASETS = {"wine": "Wine", "digits": "Digits", "synthetic_2000d": "Synthetic 2,000D"}
INK, MUTED, GRID = "#132D43", "#496174", "#D9E4EB"
TEAL, BLUE, AMBER, PURPLE = "#00796F", "#235AB3", "#C55516", "#7045AD"
MODELS = {
    "svm_scaled": "SVM, standardized",
    "svm_raw": "SVM, raw",
    "rf100": "Forest, 100 trees",
    "rf10_depth5": "Forest, 10 shallow trees",
    "centroid_raw": "Cosine centroids, raw",
    "centroid_scaled": "Cosine centroids, scaled",
    "tnc_v1_scaled_rank2": "TNC v1, rank two",
    "phase_rf10": "Mapped forest",
    "enhanced_dense": "Dense hybrid",
    "enhanced_tt2": "Rank-two hybrid",
    "phase_dense_only": "Dense prototypes",
    "phase_tt2_only": "Rank-two prototypes",
    "hybrid_qi": "Two-forest hybrid",
    "pca_rf50": "PCA + 50 trees",
    "qidr_rf50": "QIDR + 50 trees",
}
FORESTS = {"phase_rf10": MUTED, "enhanced_dense": PURPLE,
           "enhanced_tt2": TEAL, "rf100": BLUE}


def load_runs():
    """Validate the displayed means against all 15 scores for each model."""
    runs = []
    for name in DATASETS:
        run = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
        if run["dataset"] != name or (run["splits"], run["repeats"]) != (3, 5):
            raise ValueError(f"Unexpected benchmark configuration for {name}")
        if set(run["summary"]) != set(MODELS) or len(run["results"]) != 15 * len(MODELS):
            raise ValueError(f"Expected 15 models and 225 results in {name}")
        for key in MODELS:
            rows = [r for r in run["results"] if r["model"] == key]
            if sorted(r["split_id"] for r in rows) != list(range(15)):
                raise ValueError(f"Incomplete folds for {key} in {name}")
            for metric in ("accuracy", "fit_seconds", "predict_batch_seconds"):
                if not isclose(mean(r[metric] for r in rows), value(run, key, metric)):
                    raise ValueError(f"{name} / {key} / {metric} disagrees with the folds")
        runs.append(run)
    return runs


def value(run, key, metric="accuracy"):
    return run["summary"][key][metric]["mean"]


def label(fig, x, y, text, size=13, color=INK, bold=False, align="left"):
    fig.text(x, y, text, va="center", ha=align, fontsize=size, color=color,
             weight="bold" if bold else "normal")


def panel(height, title, subtitle):
    fig = Figure(figsize=(12, height), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    label(fig, .035, 1 - .34 / height, title, 19, INK, True)
    label(fig, .035, 1 - .72 / height, subtitle, 12.5, MUTED)
    return fig


def save(fig, stem):
    fig.savefig(OUTPUT / f"{stem}.png", pil_kwargs={"optimize": True})
    fig.clear()


def accuracy_grid(runs):
    fig = panel(8.2, "Classification accuracy",
                "Mean of 15 held-out scores per model. Darker cells indicate higher accuracy.")
    colors = LinearSegmentedColormap.from_list("scores", ["#F1F5F9", "#92DAD1", "#006C68", "#113451"])
    for i, title in enumerate(DATASETS.values()):
        label(fig, .456 + i * .205, .846, title, 13, INK, True, "center")
    best = [max(value(run, key) for key in MODELS) for run in runs]
    for j, (key, title) in enumerate(MODELS.items()):
        y = .799 - .052 * j
        label(fig, .035, y, title, 12.5, TEAL if key == "enhanced_tt2" else INK,
              key == "enhanced_tt2")
        for i, run in enumerate(runs):
            score = value(run, key)
            x = .456 + i * .205
            color = colors(np.clip((score - .50) / .50, 0, 1))
            fig.add_artist(Rectangle((x - .100, y - .024), .20, .048,
                                     facecolor=color, edgecolor="none"))
            label(fig, x, y, f"{score:.2%}", 13, "white" if score >= .78 else INK,
                  score == best[i], "center")
    label(fig, .035, .024, "Bold values mark the highest mean in each dataset.", 11, MUTED)
    save(fig, "classification-accuracy")


def tradeoff(runs):
    fig = panel(5.0, "Accuracy versus training time",
                "Higher and farther left means more accurate and faster to fit. The time axis is logarithmic.")
    series = [
        ("svm_raw", "Raw SVM", AMBER, "^"), ("svm_scaled", "Scaled SVM", PURPLE, "s"),
        ("rf100", "100 trees", BLUE, "D"), ("enhanced_tt2", "Rank-two hybrid", TEAL, "o"),
        (None, "Other models", "#8296A6", "o"),
    ]
    legend = fig.add_axes([.04, .745, .92, .085])
    legend.axis("off")
    for x, (_, title, color, marker) in zip((.015, .195, .39, .557, .81), series):
        legend.plot(x, .48, marker=marker, ms=9, color=color, transform=legend.transAxes)
        legend.text(x + .018, .48, title, fontsize=12, va="center", color=INK, transform=legend.transAxes)
    highlights = {item[0]: item[2:] for item in series}
    for col, run in enumerate(runs):
        ax = fig.add_axes([.073 + .311 * col, .175, .271, .475])
        ax.set(xscale="log", xlim=(.45, 5000), ylim=(48, 102))
        ax.set_title(DATASETS[run["dataset"]], fontsize=13, weight="bold", pad=9, color=INK)
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        ax.set_yticks(range(50, 101, 10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}%"))
        ax.tick_params(which="both", length=0, labelsize=10.5, colors=MUTED, labelleft=col == 0)
        ax.grid(color=GRID, linewidth=.8)
        for key in MODELS:
            color, marker = highlights.get(key, highlights[None])
            ax.scatter(1000 * value(run, key, "fit_seconds"), 100 * value(run, key),
                       s=115 if key in highlights else 46, marker=marker, color=color,
                       linewidths=.9, edgecolor="white", zorder=4 if key in highlights else 3)
    label(fig, .51, .051, "Mean fit time in milliseconds", 12, MUTED, align="center")
    save(fig, "accuracy-vs-time")


def timing(runs):
    fig = panel(7.2, "Forest and hybrid runtimes",
                "Mean milliseconds per fold. Bar lengths share a scale within each dataset and timing column.")
    for x, title in ((.35, "Fit, including preprocessing"), (.68, "Predict the test batch")):
        label(fig, x, .836, title, 12.3, INK, True)
    for i, run in enumerate(runs):
        top = .77 - i * .261
        sizes = [r["test_size"] for r in run["results"]]
        count = str(min(sizes)) if min(sizes) == max(sizes) else f"{min(sizes)}–{max(sizes)}"
        label(fig, .035, top, DATASETS[run["dataset"]], 13.5, INK, True)
        label(fig, .35, top, f"{count} test rows", 11.5, MUTED)
        for j, (key, color) in enumerate(FORESTS.items()):
            y = top - .052 - j * .0485
            label(fig, .046, y, MODELS[key], 12.3)
            for x, metric in ((.35, "fit_seconds"), (.68, "predict_batch_seconds")):
                maximum = max(value(run, m, metric) for m in FORESTS)
                duration = value(run, key, metric)
                for width, fill in ((.184, "#EFF4F7"), (.184 * duration / maximum, color)):
                    fig.add_artist(Rectangle((x, y - .012), width, .024, color=fill, lw=0))
                label(fig, x + .286, y, f"{duration * 1000:,.2f}", 12, INK, align="right")
    save(fig, "fit-and-predict")


def rank_effect(runs):
    fig = panel(4.35, "Does a rank cap improve the hybrid?",
                "Each tile compares rank two with dense prototypes on the same fold. Three folds form one repeat.")
    for i in range(5):
        label(fig, .283 + i * .135, .70, f"Repeat {i+1}", 11.5, MUTED, True, "center")
    label(fig, .922, .70, "Mean Δ", 11.5, MUTED, True, "center")
    for row, run in enumerate(runs):
        y = .555 - row * .15
        label(fig, .035, y, DATASETS[run["dataset"]], 12.3, INK, True)
        pairs = {(r["split_id"], r["model"]): r["accuracy"] for r in run["results"]}
        changes = [100 * (pairs[i, "enhanced_tt2"] - pairs[i, "enhanced_dense"]) for i in range(15)]
        for i, change in enumerate(changes):
            repeat, fold = divmod(i, 3)
            x = .283 + repeat * .135 + (fold - 1) * .039
            color, symbol = (TEAL, "+") if change > 0 else (AMBER, "−") if change < 0 else (GRID, "=")
            fig.add_artist(Rectangle((x - .0173, y - .0477), .0346, .0954, color=color, lw=0))
            label(fig, x, y, symbol, 15, "white" if change else INK, True, "center")
        label(fig, .922, y, f"{mean(changes):+.2f}".replace("-", "−"), 14, INK, True, "center")
    label(fig, .035, .083, "+  Higher", 12, TEAL, True)
    label(fig, .193, .083, "=  Tied", 12, MUTED, True)
    label(fig, .326, .083, "−  Lower", 12, AMBER, True)
    label(fig, .965, .083, "Mean Δ in percentage points", 12, MUTED, align="right")
    save(fig, "rank-effect")


def optimization():
    trials = json.loads((DATA / "search.json").read_text(encoding="utf-8"))
    fig = panel(4.65, "Search quality at an equal evaluation budget",
                "Mean best score over five seeds. Each method used 1,200 evaluations per trial. Closer to zero is better.")
    for i, name in enumerate(("sphere", "rastrigin", "rosenbrock")):
        group = [r for r in trials if r["function"] == name]
        if sorted(r["seed"] for r in group) != list(range(42, 47)) or any(
            r["calls_per_method"] != 1200 or r["dimensions"] != 10 for r in group
        ):
            raise ValueError(f"Unexpected search trials for {name}")
        x = .035 + i * .32
        label(fig, x, .70, name.capitalize(), 14.5, INK, True)
        scores = [mean(r[k] for r in group) for k in ("search", "random_search")]
        for j, (method, color) in enumerate((("Population", TEAL), ("Random", MUTED))):
            y = .548 - j * .225
            label(fig, x, y, method, 12.3)
            label(fig, x + .279, y, f"{scores[j]:,.2f}".replace("-", "−"), 12.3, color, True, "right")
            width = .279 * abs(scores[j]) / max(map(abs, scores))
            fig.add_artist(Rectangle((x + .279 - width, y - .104), width, .052, color=color, lw=0))
        fig.add_artist(Rectangle((x + .279, .201), .0014, .29, color=GRID, lw=0))
    label(fig, .035, .076, "Bars extend left from zero. Compare lengths within each objective.", 12, MUTED)
    save(fig, "search-quality")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    with mpl.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.bottom": False, "axes.spines.left": False,
                         "axes.spines.right": False}):
        accuracy_grid(runs)
        tradeoff(runs)
        timing(runs)
        rank_effect(runs)
        optimization()


if __name__ == "__main__":
    main()
