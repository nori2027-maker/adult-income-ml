"""Non-AI baselines (docs/decisions.md, D12).

Each baseline is a fixed rule with no learned parameters. They follow the
scikit-learn estimator interface (fit / predict / predict_proba) so the same
cross-validation code can score them alongside the ML models.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

MARRIED_WITH_SPOUSE = {"Married-civ-spouse", "Married-AF-spouse"}
DEGREE_EDUCATION_NUM = 13  # Bachelors


class _RuleClassifier(ClassifierMixin, BaseEstimator):
    """Base class: subclasses implement `_rule(X) -> boolean array`."""

    required_columns: tuple = ()

    def fit(self, X, y=None):
        missing = [c for c in self.required_columns if c not in X.columns]
        if missing:
            raise ValueError(f"{type(self).__name__} needs columns {missing}")
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.asarray(self._rule(X), dtype=int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


class MajorityBaseline(_RuleClassifier):
    """(a) Predict <=50K for everyone."""

    def _rule(self, X: pd.DataFrame):
        return np.zeros(len(X), dtype=bool)


class EducationRule(_RuleClassifier):
    """(b) education_num >= 13 (Bachelors or higher) -> >50K."""

    required_columns = ("education_num",)

    def _rule(self, X: pd.DataFrame):
        return (X["education_num"] >= DEGREE_EDUCATION_NUM).to_numpy()


class ConsideredRule(_RuleClassifier):
    """(c) (married with spouse AND education_num >= 13) OR capital_gain > 0 -> >50K.

    A missing marital_status counts as "not married"; a missing capital_gain
    counts as 0, so the rule never fails on incomplete rows.
    """

    required_columns = ("marital_status", "education_num", "capital_gain")

    def _rule(self, X: pd.DataFrame):
        married = X["marital_status"].isin(MARRIED_WITH_SPOUSE).to_numpy()
        degree = (X["education_num"] >= DEGREE_EDUCATION_NUM).to_numpy()
        gain = (X["capital_gain"].fillna(0) > 0).to_numpy()
        return (married & degree) | gain


BASELINES = {
    "baseline_majority": MajorityBaseline,
    "baseline_education_rule": EducationRule,
    "baseline_considered_rule": ConsideredRule,
}

BASELINE_LABELS = {
    "baseline_majority": "(a) Always <=50K",
    "baseline_education_rule": "(b) education_num >= 13",
    "baseline_considered_rule": "(c) Married & degree, or capital gain",
}
