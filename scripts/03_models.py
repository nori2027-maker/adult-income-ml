"""Phase 3: train and tune the two ML models on three feature sets (CV only).

Development set only; the test set is NOT loaded (D2). For each model x
feature set:
  1. tune hyperparameters with 5-fold CV PR-AUC (D19);
  2. re-run 5-fold CV with the best hyperparameters, saving out-of-fold scores;
  3. choose the F1-maximizing threshold on the out-of-fold scores (D11);
  4. report all metrics at 0.5 and at the tuned threshold, plus fit time.

Usage:
    python scripts/03_models.py

Writes results/figures/models_*.png and the "phase3_models" section of
results/metrics.json.
"""
import os
import platform
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV

from adult_ml import config, data, evaluate, results_io
from adult_ml.baselines import BASELINE_LABELS, ConsideredRule
from adult_ml.models import MODEL_LABELS, PARAM_GRIDS, make_model
from adult_ml.plotting import BLUE, ORANGE, TEXT, TEXT_SECONDARY, apply_style, save

MODEL_COLORS = {"logistic_regression": BLUE, "hist_gradient_boosting": ORANGE}
FS_LABELS = {"main": "main", "no_capital": "no_capital", "no_relationship": "no_relationship"}


def tune(kind, cols, X, y):
    search = GridSearchCV(make_model(kind, cols), PARAM_GRIDS[kind],
                          scoring="average_precision", cv=evaluate.cv_splitter(),
                          n_jobs=-1, refit=False)
    search.fit(X[cols], y)
    res = search.cv_results_
    table = [{"params": {k.replace("clf__", ""): v for k, v in p.items()},
              "pr_auc_mean": round(float(m), 4), "pr_auc_std": round(float(s), 4)}
             for p, m, s in zip(res["params"], res["mean_test_score"], res["std_test_score"])]
    return search.best_params_, table


def importance(kind, params, X, y):
    """Permutation importance (drop in PR-AUC) on CV fold 1's validation part."""
    cols = config.MODEL_FEATURES
    train_idx, val_idx = next(evaluate.cv_splitter().split(X, y))
    model = make_model(kind, cols).set_params(**params).fit(X[cols].iloc[train_idx], y[train_idx])
    r = permutation_importance(model, X[cols].iloc[val_idx], y[val_idx],
                               scoring="average_precision", n_repeats=5,
                               random_state=config.RANDOM_STATE, n_jobs=-1)
    return {c: {"mean": round(float(m), 4), "std": round(float(s), 4)}
            for c, m, s in zip(cols, r.importances_mean, r.importances_std)}


def lr_coefficients(params, X, y, top=12):
    """Largest logistic-regression coefficients (fit on the whole development set)."""
    model = make_model("logistic_regression", config.MODEL_FEATURES).set_params(**params)
    model.fit(X[config.MODEL_FEATURES], y)
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    order = np.argsort(-np.abs(coefs))[:top]
    return {str(names[i]): round(float(coefs[i]), 3) for i in order}


def main() -> int:
    try:
        df = data.load_split("train")  # development set only
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    X = df[config.MODEL_FEATURES]
    y = df[config.TARGET].to_numpy()

    # Baseline (c), same CV folds, for comparison.
    base_cv, base_oof = evaluate.cross_validate(ConsideredRule(), X, y)
    base_pred = base_oof.astype(int)

    results, oof_main = {}, {}
    for kind in MODEL_LABELS:
        results[kind] = {}
        for fs, cols in config.FEATURE_SETS.items():
            print(f"[{kind} / {fs}] tuning ...", flush=True)
            best, grid_table = tune(kind, cols, X, y)
            est = make_model(kind, cols).set_params(**best)
            cv_default, oof = evaluate.cross_validate(est, X[cols], y, threshold=0.5)
            thr = evaluate.best_f1_threshold(y, oof)
            cv_tuned = evaluate.metrics_at_threshold(X[cols], y, oof, thr)
            if fs == "main":
                oof_main[kind] = (oof, thr)
            results[kind][fs] = {
                "features": cols,
                "best_params": {k.replace("clf__", ""): v for k, v in best.items()},
                "tuning_grid": grid_table,
                "cv_threshold_0.5": cv_default,
                "cv_tuned_threshold": cv_tuned,
                "fit_seconds_mean": cv_default["fit_seconds_mean"],
                "predict_seconds_mean": cv_default["predict_seconds_mean"],
                "delta_vs_baseline_c": {
                    m: round(cv_tuned["mean"][m] - base_cv["mean"][m], 4)
                    for m in evaluate.METRIC_NAMES},
            }
            m = cv_tuned["mean"]
            print(f"    thr {thr:.3f}  F1 {m['f1']:.4f}  P {m['precision']:.4f}  "
                  f"R {m['recall']:.4f}  PR-AUC {m['pr_auc']:.4f}  "
                  f"fit {cv_default['fit_seconds_mean']:.2f}s", flush=True)

    print("Permutation importance and coefficients ...", flush=True)
    interp = {
        "permutation_importance_pr_auc": {
            kind: importance(kind, {f"clf__{k}": v for k, v in
                                    results[kind]["main"]["best_params"].items()}, X, y)
            for kind in MODEL_LABELS},
        "logistic_regression_top_coefficients": lr_coefficients(
            {f"clf__{k}": v for k, v in
             results["logistic_regression"]["main"]["best_params"].items()}, X, y),
    }

    apply_style()
    figures = {}

    # Figure 1: F1 and PR-AUC by model x feature set, with baseline (c) --------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fsets = list(config.FEATURE_SETS)
    x = np.arange(len(fsets))
    width = 0.36
    for ax, metric, title in [(axes[0], "f1", "F1 at tuned threshold (primary)"),
                              (axes[1], "pr_auc", "PR-AUC (secondary)")]:
        for i, kind in enumerate(MODEL_LABELS):
            means = [results[kind][fs]["cv_tuned_threshold"]["mean"][metric] for fs in fsets]
            stds = [results[kind][fs]["cv_tuned_threshold"]["std"][metric] for fs in fsets]
            pos = x + (i - 0.5) * (width + 0.02)
            ax.bar(pos, means, width, yerr=stds, color=MODEL_COLORS[kind],
                   label=MODEL_LABELS[kind],
                   error_kw=dict(ecolor=TEXT_SECONDARY, lw=1, capsize=2))
            for p, v in zip(pos, means):
                ax.text(p, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, color=TEXT_SECONDARY)
        b = base_cv["mean"][metric]
        ax.axhline(b, color=TEXT, linestyle="--", linewidth=1,
                   label=f"Baseline (c): {b:.3f}")
        ax.set_xticks(x, [FS_LABELS[f] for f in fsets])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.set_ylabel("5-fold CV mean ± std")
        ax.legend(loc="upper right", fontsize=8, ncols=3)
    fig.suptitle("Models vs. baseline (c) on the development set", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["models_cv_comparison"] = save(fig, "models_cv_comparison")

    # Figure 2: precision-recall curves (main features, out-of-fold) ------------
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for kind, (oof, thr) in oof_main.items():
        p, r, t = precision_recall_curve(y, oof)
        ax.plot(r, p, color=MODEL_COLORS[kind], linewidth=2, label=MODEL_LABELS[kind])
        pred = (oof >= thr).astype(int)
        rp, pp = pred[y == 1].mean(), y[pred == 1].mean()
        ax.plot(rp, pp, "o", markersize=8, color=MODEL_COLORS[kind],
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"threshold {thr:.2f}", (rp, pp), xytext=(8, 6),
                    textcoords="offset points", fontsize=8, color=TEXT_SECONDARY)
    rb, pb = base_pred[y == 1].mean(), y[base_pred == 1].mean()
    ax.plot(rb, pb, "X", markersize=10, color=TEXT, label=BASELINE_LABELS["baseline_considered_rule"])
    ax.axhline(y.mean(), color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(0.01, y.mean() + 0.01, f"random ranking = {y.mean():.2f}", fontsize=8,
            color=TEXT_SECONDARY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (share of >50K found)")
    ax.set_ylabel("Precision (share of predicted >50K that are correct)")
    ax.set_title("Precision-recall curves, main features (out-of-fold)")
    ax.legend(loc="lower left", fontsize=8.5)
    figures["models_pr_curve"] = save(fig, "models_pr_curve")

    # Figure 3: F1 vs threshold (why the threshold matters) ----------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.linspace(0.05, 0.95, 91)
    for kind, (oof, thr) in oof_main.items():
        f1s = [f1_score(y, (oof >= t).astype(int)) for t in grid]
        ax.plot(grid, f1s, color=MODEL_COLORS[kind], linewidth=2, label=MODEL_LABELS[kind])
        ax.plot(thr, f1_score(y, (oof >= thr).astype(int)), "o", markersize=8,
                color=MODEL_COLORS[kind], markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0.5, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.text(0.505, 0.05, "default 0.5", fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Decision threshold on P(>50K)")
    ax.set_ylabel("F1 (out-of-fold)")
    ax.set_title("F1 depends on the threshold; dots = chosen threshold")
    ax.legend(loc="upper right", fontsize=8.5)
    figures["models_f1_vs_threshold"] = save(fig, "models_f1_vs_threshold")

    # Figure 4: permutation importance (main features) -------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, kind in zip(axes, MODEL_LABELS):
        imp = interp["permutation_importance_pr_auc"][kind]
        order = sorted(imp, key=lambda c: imp[c]["mean"])
        ax.barh(order, [imp[c]["mean"] for c in order],
                xerr=[imp[c]["std"] for c in order], color=MODEL_COLORS[kind], height=0.7,
                error_kw=dict(ecolor=TEXT_SECONDARY, lw=1, capsize=2))
        ax.grid(axis="y", visible=False)
        ax.set_title(MODEL_LABELS[kind])
        ax.set_xlabel("Drop in PR-AUC when the column is shuffled")
    fig.suptitle("Which inputs each model relies on (permutation importance, CV fold 1)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["models_permutation_importance"] = save(fig, "models_permutation_importance")

    results_io.update_metrics("phase3_models", {
        "data": "development set only (5-fold CV); test set not used",
        "tuning_metric": "pr_auc",
        "threshold_rule": "maximize F1 on out-of-fold scores",
        "baseline_c": {"label": BASELINE_LABELS["baseline_considered_rule"], **base_cv},
        "models": results,
        "interpretation": interp,
        "timing_note": "Wall-clock seconds per CV fold on the author's machine; "
                       "varies by hardware.",
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "figures": figures,
    })
    print("\n".join(figures.values()))
    print(f"Wrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
