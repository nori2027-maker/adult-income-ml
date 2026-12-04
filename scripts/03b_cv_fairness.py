"""Phase 3b: compare HGB main vs. no_relationship by sex, on out-of-fold CV predictions.

Used to choose the final feature set BEFORE the test set is touched (D22).
Development set only. Hyperparameters and thresholds are read from the
"phase3_models" section of results/metrics.json (run scripts/03_models.py first).

Usage:
    python scripts/03b_cv_fairness.py

Writes results/figures/cv_fairness_by_sex.png and the "phase3b_cv_fairness"
section of results/metrics.json.
"""
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from adult_ml import config, data, evaluate, results_io
from adult_ml.models import make_model
from adult_ml.plotting import BLUE, ORANGE, TEXT_SECONDARY, apply_style, save

KIND = "hist_gradient_boosting"
FEATURE_SETS = ["main", "no_relationship"]
GROUPS = ["Male", "Female"]
METRICS = ["precision", "recall", "f1", "selection_rate"]
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1",
                 "selection_rate": "Predicted >50K rate"}


def group_metrics(y, pred) -> dict:
    return {
        "n": int(len(y)),
        "actual_positive_rate": round(float(y.mean()), 4),
        "selection_rate": round(float(pred.mean()), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
    }


def main() -> int:
    phase3 = results_io.load_metrics().get("phase3_models")
    if phase3 is None:
        print("ERROR: run scripts/03_models.py first.", file=sys.stderr)
        return 1
    try:
        df = data.load_split("train")  # development set only
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    y = df[config.TARGET].to_numpy()
    sex = df["sex"].to_numpy()

    results, oofs = {}, {}
    for fs in FEATURE_SETS:
        cfg = phase3["models"][KIND][fs]
        cols = config.FEATURE_SETS[fs]
        params = {f"clf__{k}": v for k, v in cfg["best_params"].items()}
        threshold = cfg["cv_tuned_threshold"]["threshold"]
        _, oof = evaluate.cross_validate(make_model(KIND, cols).set_params(**params),
                                         df[cols], y)
        oofs[fs] = oof
        pred = (oof >= threshold).astype(int)
        by_group = {g: group_metrics(y[sex == g], pred[sex == g]) for g in GROUPS}
        gap = {m: round(by_group["Male"][m] - by_group["Female"][m], 4) for m in METRICS}
        results[fs] = {
            "threshold": threshold,
            "overall": group_metrics(y, pred),
            "by_sex": by_group,
            "gap_male_minus_female": gap,
        }
        print(f"[{fs}] threshold {threshold}")
        for g in GROUPS:
            r = by_group[g]
            print(f"  {g:6s} n={r['n']:5d}  P {r['precision']:.3f}  R {r['recall']:.3f}  "
                  f"F1 {r['f1']:.3f}  sel {r['selection_rate']:.3f}  "
                  f"actual {r['actual_positive_rate']:.3f}")
        print("  gap M-F " + "  ".join(f"{m} {gap[m]:+.3f}" for m in METRICS))

    # Sensitivity check: is the difference caused by the threshold or by the
    # features? Score each feature set at BOTH tuned thresholds.
    thresholds = {fs: results[fs]["threshold"] for fs in FEATURE_SETS}
    for fs in FEATURE_SETS:
        results[fs]["by_sex_at_each_threshold"] = {}
        for t_fs, t in thresholds.items():
            pred = (oofs[fs] >= t).astype(int)
            by_group = {g: group_metrics(y[sex == g], pred[sex == g]) for g in GROUPS}
            results[fs]["by_sex_at_each_threshold"][f"{t_fs}_threshold_{t}"] = by_group
            print(f"  [{fs} @ {t_fs} threshold {t}] Female R "
                  f"{by_group['Female']['recall']:.3f}  Male R {by_group['Male']['recall']:.3f}  "
                  f"gap {by_group['Male']['recall'] - by_group['Female']['recall']:+.3f}")

    # Where do the two feature sets disagree for women? Married women
    # (relationship = Wife) are the group that loses the proxy.
    wife = df["relationship"].to_numpy() == "Wife"
    female = sex == "Female"
    split = {}
    for fs in FEATURE_SETS:
        pred = (oofs[fs] >= thresholds[fs]).astype(int)
        split[fs] = {
            name: group_metrics(y[mask], pred[mask])
            for name, mask in [("female_wife", female & wife),
                               ("female_not_wife", female & ~wife)]}
        print(f"  [{fs}] wives R {split[fs]['female_wife']['recall']:.3f} "
              f"(n={split[fs]['female_wife']['n']}), other women R "
              f"{split[fs]['female_not_wife']['recall']:.3f}")
    for fs in FEATURE_SETS:
        results[fs]["female_by_relationship_wife"] = split[fs]

    # Figure: Male vs Female per metric, one panel per feature set -------------
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    x = np.arange(len(METRICS))
    width = 0.38
    for ax, fs in zip(axes, FEATURE_SETS):
        for i, (g, color) in enumerate(zip(GROUPS, [BLUE, ORANGE])):
            vals = [results[fs]["by_sex"][g][m] for m in METRICS]
            pos = x + (i - 0.5) * (width + 0.02)
            ax.bar(pos, vals, width, color=color, label=g)
            for p, v in zip(pos, vals):
                ax.text(p, v + 0.015, f"{v:.2f}", ha="center", fontsize=8,
                        color=TEXT_SECONDARY)
        ax.set_xticks(x, [METRIC_LABELS[m] for m in METRICS])
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"HGB, {fs} (threshold {results[fs]['threshold']:.2f})")
    axes[0].set_ylabel("Out-of-fold, development set")
    axes[0].legend(loc="upper right")
    fig.suptitle("Performance by sex: main vs. no_relationship (5-fold CV)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    figure = save(fig, "cv_fairness_by_sex")

    results_io.update_metrics("phase3b_cv_fairness", {
        "data": "development set only, out-of-fold predictions; test set not used",
        "model": KIND,
        "note": "sex is not a model input; it is used only to group the results",
        "feature_sets": results,
        "figures": {"cv_fairness_by_sex": figure},
    })
    print(f"{figure}\nWrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
