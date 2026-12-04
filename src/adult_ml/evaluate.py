"""Metrics and cross-validation (docs/decisions.md, D3, D10).

Primary metric: F1 for the >50K class. Precision and recall are always
reported next to it; PR-AUC and ROC-AUC are secondary; accuracy is reported
for context only.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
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


def cross_validate(estimator, X, y, threshold: float = 0.5) -> dict:
    """Fit on 4 folds, score on the 5th, for each of the 5 folds.

    Returns per-fold metrics, mean and std across folds, the confusion matrix
    summed over folds, and the out-of-fold scores (for threshold tuning later).
    """
    y = np.asarray(y)
    oof_score = np.zeros(len(y))
    folds = []
    for train_idx, val_idx in cv_splitter().split(X, y):
        model = clone(estimator).fit(X.iloc[train_idx], y[train_idx])
        score = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof_score[val_idx] = score
        folds.append(compute_metrics(y[val_idx], (score >= threshold).astype(int), score))

    summary = {
        "mean": {m: round(float(np.mean([f[m] for f in folds])), 4) for m in METRIC_NAMES},
        "std": {m: round(float(np.std([f[m] for f in folds])), 4) for m in METRIC_NAMES},
        "folds": [{m: round(float(f[m]), 4) for m in METRIC_NAMES} for f in folds],
        "threshold": threshold,
        "confusion_oof": confusion(y, (oof_score >= threshold).astype(int)),
    }
    return summary, oof_score
