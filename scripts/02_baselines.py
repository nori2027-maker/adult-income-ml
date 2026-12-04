"""Phase 2: cross-validation setup and the three non-AI baselines.

Uses the development set only. Each baseline is scored on the same stratified
5-fold CV validation folds that the ML models will use in Phase 3.

Usage:
    python scripts/02_baselines.py

Writes results/figures/baselines_cv.png and the "phase2_baselines" section of
results/metrics.json.
"""
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import matplotlib.pyplot as plt
import numpy as np

from adult_ml import config, data, evaluate, features, results_io
from adult_ml.baselines import BASELINE_LABELS, BASELINES
from adult_ml.plotting import AQUA, BLUE, ORANGE, TEXT_SECONDARY, apply_style, save

PLOT_METRICS = ["f1", "precision", "recall", "accuracy"]
COLORS = [BLUE, ORANGE, AQUA]  # fixed order: (a), (b), (c)


def preprocessing_summary(X) -> dict:
    """Fit the shared preprocessor once per feature set to document its output."""
    out = {}
    for name, cols in config.FEATURE_SETS.items():
        pre = features.make_preprocessor(cols).fit(X[cols])
        onehot = pre.named_transformers_["cat"].named_steps["onehot"]
        _, categorical = features.split_columns(cols)
        infrequent = {
            col: [str(v) for v in cats]
            for col, cats in zip(categorical, onehot.infrequent_categories_)
            if cats is not None
        }
        out[name] = {
            "n_input_columns": len(cols),
            "n_output_columns": int(len(pre.get_feature_names_out())),
            "infrequent_categories_merged": infrequent,
        }
    return out


def main() -> int:
    try:
        df = data.load_split("train")
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    X = df[config.MODEL_FEATURES]
    y = df[config.TARGET].to_numpy()

    results = {}
    for name, cls in BASELINES.items():
        summary, _ = evaluate.cross_validate(cls(), X, y)
        summary["label"] = BASELINE_LABELS[name]
        results[name] = summary
        m, s = summary["mean"], summary["std"]
        print(f"{BASELINE_LABELS[name]:40s} F1 {m['f1']:.3f}±{s['f1']:.3f}  "
              f"P {m['precision']:.3f}  R {m['recall']:.3f}  Acc {m['accuracy']:.3f}")

    # Figure: CV mean ± std per metric, one bar per baseline ------------------
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(PLOT_METRICS))
    width = 0.26
    for i, (name, color) in enumerate(zip(BASELINES, COLORS)):
        means = [results[name]["mean"][m] for m in PLOT_METRICS]
        stds = [results[name]["std"][m] for m in PLOT_METRICS]
        pos = x + (i - 1) * (width + 0.01)
        ax.bar(pos, means, width, yerr=stds, color=color, label=BASELINE_LABELS[name],
               error_kw=dict(ecolor=TEXT_SECONDARY, lw=1, capsize=2))
        for p, v in zip(pos, means):
            ax.text(p, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color=TEXT_SECONDARY)
    ax.set_xticks(x, ["F1 (primary)", "Precision", "Recall", "Accuracy"])
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Score (5-fold CV mean ± std)")
    ax.set_title("Non-AI baselines on the development set (5-fold CV, >50K = positive)")
    ax.legend(loc="upper left", fontsize=8.5)
    figure = save(fig, "baselines_cv")

    results_io.update_metrics("phase2_baselines", {
        "cv": {"n_splits": evaluate.N_SPLITS, "stratified": True, "shuffle": True,
               "random_state": config.RANDOM_STATE, "n_rows": int(len(y))},
        "primary_metric": "f1",
        "baselines": results,
        "preprocessing": preprocessing_summary(X),
        "figures": {"baselines_cv": figure},
    })
    print(f"{figure}\nWrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
