"""Metrics and cross-validation (docs/decisions.md, D3, D10).

Primary metric: F1 for the >50K class. Precision and recall are always
reported next to it; PR-AUC and ROC-AUC are secondary; accuracy is reported
for context only.
"""
import time

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from . import config

N_SPLITS = 5
METRIC_NAMES = ["f1", "precision", "recall", "pr_auc", "roc_auc", "accuracy"]


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    """All metrics for one set of predictions. `y_score` = P(>50K)."""
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # Precision is undefined when nothing is predicted positive; report 0.
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def confusion(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _summarize_folds(folds) -> dict:
    return {
        "mean": {m: round(float(np.mean([f[m] for f in folds])), 4) for m in METRIC_NAMES},
        "std": {m: round(float(np.std([f[m] for f in folds])), 4) for m in METRIC_NAMES},
        "folds": [{m: round(float(f[m]), 4) for m in METRIC_NAMES} for f in folds],
    }


def cross_validate(estimator, X, y, threshold: float = 0.5):
    """Fit on 4 folds, score on the 5th, for each of the 5 folds.

    Returns (summary, oof_score). The summary has per-fold metrics, mean and
    std across folds, the confusion matrix summed over folds, and the mean
    wall-clock fit / predict time per fold. `oof_score` holds the out-of-fold
    P(>50K) for every development row (used for threshold tuning).
    """
    y = np.asarray(y)
    oof_score = np.zeros(len(y))
    folds, fit_s, pred_s = [], [], []
    for train_idx, val_idx in cv_splitter().split(X, y):
        t0 = time.perf_counter()
        model = clone(estimator).fit(X.iloc[train_idx], y[train_idx])
        t1 = time.perf_counter()
        score = model.predict_proba(X.iloc[val_idx])[:, 1]
        t2 = time.perf_counter()
        fit_s.append(t1 - t0)
        pred_s.append(t2 - t1)
        oof_score[val_idx] = score
        folds.append(compute_metrics(y[val_idx], (score >= threshold).astype(int), score))

    summary = _summarize_folds(folds)
    summary.update({
        "threshold": threshold,
        "confusion_oof": confusion(y, (oof_score >= threshold).astype(int)),
        "fit_seconds_mean": round(float(np.mean(fit_s)), 3),
        "predict_seconds_mean": round(float(np.mean(pred_s)), 3),
    })
    return summary, oof_score


def metrics_at_threshold(X, y, oof_score, threshold: float) -> dict:
    """Re-score saved out-of-fold predictions at a new threshold, fold by fold.

    Uses the same deterministic CV split, so the folds match cross_validate().
    """
    y = np.asarray(y)
    folds = []
    for _, val_idx in cv_splitter().split(X, y):
        s = oof_score[val_idx]
        folds.append(compute_metrics(y[val_idx], (s >= threshold).astype(int), s))
    summary = _summarize_folds(folds)
    summary.update({
        "threshold": round(float(threshold), 4),
        "confusion_oof": confusion(y, (oof_score >= threshold).astype(int)),
    })
    return summary


def best_f1_threshold(y, score) -> float:
    """Threshold that maximizes F1 on (y, score) (D11)."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    # precision/recall have one more entry than thresholds; drop the last point.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])
