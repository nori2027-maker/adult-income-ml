"""Phase 4: one-time evaluation on the held-out test set (adult.test).

Nothing here is tuned. Hyperparameters and thresholds are read from the
"phase3_models" section of results/metrics.json, exactly as chosen with
cross-validation; the final model (HGB, main features) was chosen in D13/D22
before this script was first run. Each model is re-fit once on the full
development set and scored once on the test set.

Usage:
    python scripts/04_test_eval.py

Writes results/figures/test_*.png and the "phase4_test" section of
results/metrics.json.
"""
import hashlib
import json
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import matplotlib.pyplot as plt
import numpy as np

from adult_ml import config, data, evaluate, results_io
from adult_ml.baselines import BASELINE_LABELS, BASELINES
from adult_ml.models import MODEL_LABELS, make_model
from adult_ml.plotting import (BLUE, ORANGE, TEXT, TEXT_SECONDARY, apply_style, save)

FINAL = "hgb_main"
N_BOOTSTRAP = 1000
GROUPS = ["Male", "Female"]

# (key, label, kind, feature set); kind None = rule baseline
ML_MODELS = [
    ("hgb_main", "HGB, main (FINAL)", "hist_gradient_boosting", "main"),
    ("lr_main", "Logistic regression, main", "logistic_regression", "main"),
    ("hgb_no_capital", "HGB, no_capital", "hist_gradient_boosting", "no_capital"),
    ("hgb_no_relationship", "HGB, no_relationship", "hist_gradient_boosting", "no_relationship"),
]


def frozen_settings(phase3) -> dict:
    """The exact pre-test settings, plus a hash so they can be audited."""
    settings = {
        key: {"kind": kind, "feature_set": fs,
              "params": phase3["models"][kind][fs]["best_params"],
              "threshold": phase3["models"][kind][fs]["cv_tuned_threshold"]["threshold"]}
        for key, _, kind, fs in ML_MODELS
    }
    blob = json.dumps(settings, sort_keys=True).encode()
    return settings, hashlib.sha256(blob).hexdigest()


def f1_from_counts(y, pred):
    tp = (y & pred).sum(axis=-1)
    fp = (~y & pred).sum(axis=-1)
    fn = (y & ~pred).sum(axis=-1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def bootstrap_f1_ci(y, pred, rng_idx) -> list:
    """95% percentile bootstrap interval for F1 (same resamples for every model)."""
    yb = y[rng_idx].astype(bool)
    pb = pred[rng_idx].astype(bool)
    f1s = f1_from_counts(yb, pb)
    return [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)]


def by_sex(y, pred, score, sex) -> dict:
    out = {}
    for g in GROUPS:
        m = sex == g
        met = evaluate.compute_metrics(y[m], pred[m], score[m])
        out[g] = {
            "n": int(m.sum()),
            "actual_positive_rate": round(float(y[m].mean()), 4),
            "selection_rate": round(float(pred[m].mean()), 4),
            **{k: round(float(met[k]), 4) for k in ("precision", "recall", "f1")},
            "confusion": evaluate.confusion(y[m], pred[m]),
        }
    out["gap_male_minus_female"] = {
        k: round(out["Male"][k] - out["Female"][k], 4)
        for k in ("precision", "recall", "f1", "selection_rate")}
    return out


def main() -> int:
    phase3 = results_io.load_metrics().get("phase3_models")
    if phase3 is None:
        print("ERROR: run scripts/03_models.py first.", file=sys.stderr)
        return 1
    try:
        dev = data.load_split("train")
        test = data.load_split("test")
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    X_dev, y_dev = dev[config.MODEL_FEATURES], dev[config.TARGET].to_numpy()
    X_test, y_test = test[config.MODEL_FEATURES], test[config.TARGET].to_numpy()
    sex = test["sex"].to_numpy()
    settings, settings_hash = frozen_settings(phase3)

    rng = np.random.default_rng(config.RANDOM_STATE)
    boot_idx = rng.integers(0, len(y_test), size=(N_BOOTSTRAP, len(y_test)))

    results = {}

    def record(key, label, pred, score, threshold, cv_mean=None):
        met = evaluate.compute_metrics(y_test, pred, score)
        entry = {
            "label": label,
            "threshold": threshold,
            "test": {k: round(float(v), 4) for k, v in met.items()},
            "f1_95ci": bootstrap_f1_ci(y_test, pred, boot_idx),
            "confusion": evaluate.confusion(y_test, pred),
            "by_sex": by_sex(y_test, pred, score, sex),
        }
        if cv_mean is not None:
            entry["cv_mean"] = cv_mean
            entry["test_minus_cv"] = {k: round(entry["test"][k] - cv_mean[k], 4)
                                      for k in evaluate.METRIC_NAMES}
        results[key] = entry
        t = entry["test"]
        print(f"{label:40s} F1 {t['f1']:.4f} [{entry['f1_95ci'][0]:.3f}, "
              f"{entry['f1_95ci'][1]:.3f}]  P {t['precision']:.4f}  R {t['recall']:.4f}  "
              f"PR-AUC {t['pr_auc']:.4f}  Acc {t['accuracy']:.4f}")

    # Baselines: no fitting needed, but fit() checks the required columns.
    for name, cls in BASELINES.items():
        rule = cls().fit(X_dev, y_dev)
        pred = rule.predict(X_test)
        record(name, BASELINE_LABELS[name], pred, pred.astype(float), None)

    # ML models: re-fit once on the full development set with frozen settings.
    for key, label, kind, fs in ML_MODELS:
        s = settings[key]
        cols = config.FEATURE_SETS[fs]
        model = make_model(kind, cols).set_params(
            **{f"clf__{k}": v for k, v in s["params"].items()})
        model.fit(X_dev[cols], y_dev)
        score = model.predict_proba(X_test[cols])[:, 1]
        pred = (score >= s["threshold"]).astype(int)
        cv_mean = phase3["models"][kind][fs]["cv_tuned_threshold"]["mean"]
        record(key, label, pred, score, s["threshold"], cv_mean)

    # --- Figures -----------------------------------------------------------------
    apply_style()
    figures = {}

    # 1. F1 with 95% bootstrap CI for every method
    order = list(BASELINES) + [k for k, *_ in ML_MODELS][::-1]
    order = [k for k in order]  # baselines at bottom, final model on top
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ys = np.arange(len(order))
    for yi, k in enumerate(order):
        r = results[k]
        f1, (lo, hi) = r["test"]["f1"], r["f1_95ci"]
        color = ORANGE if k == FINAL else BLUE
        ax.barh(yi, f1, color=color, height=0.65)
        ax.errorbar(f1, yi, xerr=[[f1 - lo], [hi - f1]], color=TEXT_SECONDARY, lw=1, capsize=3)
        # 4 decimals = the stored value; avoids rounding an already-rounded number.
        ax.text(hi + 0.01, yi, f"{f1:.4f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(ys, [results[k]["label"] for k in order])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 on the held-out test set (bars: 95% bootstrap interval)")
    ax.set_title(f"Test set results (n = {len(y_test):,}, evaluated once)")
    figures["test_f1_comparison"] = save(fig, "test_f1_comparison")

    # 2. Results by sex for the ML models
    ml_keys = [k for k, *_ in ML_MODELS]
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
               ("selection_rate", "Predicted >50K rate")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    x = np.arange(len(ml_keys))
    width = 0.38
    for ax, (m, title) in zip(axes, metrics):
        for i, (g, color) in enumerate(zip(GROUPS, [BLUE, ORANGE])):
            vals = [results[k]["by_sex"][g][m] for k in ml_keys]
            pos = x + (i - 0.5) * (width + 0.02)
            ax.bar(pos, vals, width, color=color, label=g)
            for p, v in zip(pos, vals):
                ax.text(p, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=TEXT_SECONDARY)
        if m == "selection_rate":
            for g, ls in zip(GROUPS, ["--", ":"]):
                actual = results[FINAL]["by_sex"][g]["actual_positive_rate"]
                ax.axhline(actual, color=TEXT_SECONDARY, linestyle=ls, linewidth=1,
                           label=f"actual {g} rate {actual:.2f}")
        ax.set_xticks(x, ["HGB main\n(final)", "LR main", "HGB\nno_capital",
                          "HGB\nno_relationship"], fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Test set results by sex (sex is not a model input)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["test_by_sex"] = save(fig, "test_by_sex")

    # 3. Confusion matrix of the final model
    c = results[FINAL]["confusion"]
    mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max() * 1.6)
    labels = [["True negative", "False positive"], ["False negative\n(missed >50K)", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{mat[i, j]:,}", ha="center", va="center",
                    fontsize=9, color=TEXT)
    ax.set_xticks([0, 1], ["<=50K", ">50K"])
    ax.set_yticks([0, 1], ["<=50K", ">50K"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    ax.set_title("Final model (HGB, main) on the test set")
    figures["test_confusion_final"] = save(fig, "test_confusion_final")

    results_io.update_metrics("phase4_test", {
        "data": "held-out test set (adult.test), evaluated once",
        "n_test": int(len(y_test)),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "final_model": FINAL,
        "frozen_settings": settings,
        "frozen_settings_sha256": settings_hash,
        "training": "each ML model re-fit once on the full development set (32,561 rows)",
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "interval": "95% percentile",
                      "random_state": config.RANDOM_STATE},
        "results": results,
        "figures": figures,
    })
    print("\n".join(figures.values()))
    print(f"Wrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
