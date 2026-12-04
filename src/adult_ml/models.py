"""The two ML models and their hyperparameter grids (docs/decisions.md, D13, D19).

Each model is a single scikit-learn Pipeline: preprocessing + classifier, so
preprocessing is re-fit inside every CV training fold (no leakage from the
validation fold).
"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config, features

MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "hist_gradient_boosting": "Gradient boosting (HGB)",
}

# Small grids around common defaults; tuned by 5-fold CV PR-AUC (D19).
PARAM_GRIDS = {
    "logistic_regression": {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
    },
    "hist_gradient_boosting": {
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_leaf_nodes": [15, 31],
        "clf__max_iter": [200, 400],
    },
}


def make_model(kind: str, feature_cols) -> Pipeline:
    if kind == "logistic_regression":
        pre = features.make_preprocessor(feature_cols, scale_numeric=True)
        clf = LogisticRegression(max_iter=5000, random_state=config.RANDOM_STATE)
    elif kind == "hist_gradient_boosting":
        # Trees do not need scaling; one-hot keeps missing/unseen handling identical.
        pre = features.make_preprocessor(feature_cols, scale_numeric=False)
        clf = HistGradientBoostingClassifier(
            early_stopping=False,  # fixed iteration count -> fully deterministic
            random_state=config.RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind!r}")
    return Pipeline([("pre", pre), ("clf", clf)])
