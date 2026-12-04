"""Safe prediction with input validation (docs/decisions.md, D25).

Policy for unexpected input:

| Problem                                      | Handling                                  |
|----------------------------------------------|-------------------------------------------|
| Input is not a dict / list of dicts / DataFrame, or is empty | InputValidationError      |
| A required field is absent                   | InputValidationError (names the field)    |
| Numeric field is missing, "?", empty, NaN, inf | InputValidationError                    |
| Numeric field is not a number (e.g. "abc", True) | InputValidationError                  |
| Numeric field outside the allowed range (e.g. age=-5, hours_per_week=200) | InputValidationError |
| Numeric field valid but outside the training range (e.g. age=95) | prediction + warning |
| Categorical field is missing, "?", or empty  | treated as "Missing" (as in training) + warning |
| Categorical field never seen in training     | treated as "infrequent" + warning          |
| Categorical field is not text (e.g. 5)       | InputValidationError                       |
| Extra fields (e.g. sex, race, fnlwgt)        | ignored, listed in a warning               |

All problems in a request are collected and reported together, so the caller
can fix everything in one pass.
"""
import json
import math
import numbers

import numpy as np
import pandas as pd

from . import config, data
from .models import make_model

MISSING_TOKENS = {"", "?"}
LABELS = {0: config.NEGATIVE_LABEL, 1: config.POSITIVE_LABEL}


class InputValidationError(ValueError):
    """Raised when prediction input cannot be used safely. `.problems` lists every issue."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("Invalid input:\n" + "\n".join(f"  - {p}" for p in self.problems))


def _is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and v.strip() in MISSING_TOKENS:
        return True
    return v is pd.NA or v is pd.NaT


def _to_frame(records, features) -> pd.DataFrame:
    """Accept a dict, a list of dicts, or a DataFrame; check that every field is present."""
    if isinstance(records, pd.DataFrame):
        if len(records) == 0:
            raise InputValidationError(["no records given"])
        missing = [c for c in features if c not in records.columns]
        if missing:
            raise InputValidationError([f"missing required field(s): {missing}"])
        return records.reset_index(drop=True)

    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, (list, tuple)):
        raise InputValidationError([
            f"expected a dict, a list of dicts or a DataFrame, got {type(records).__name__}"])
    if len(records) == 0:
        raise InputValidationError(["no records given"])

    problems = []
    for i, r in enumerate(records):
        if not isinstance(r, dict):
            problems.append(f"row {i}: expected a dict, got {type(r).__name__}")
            continue
        missing = [c for c in features if c not in r]
        if missing:
            problems.append(f"row {i}: missing required field(s): {missing}")
    if problems:
        raise InputValidationError(problems)
    return pd.DataFrame(list(records))


class IncomePredictor:
    """The final model plus the checks that make it safe to call."""

    def __init__(self, model, features, threshold, known_categories, training_ranges):
        self.model = model
        self.features = list(features)
        self.threshold = float(threshold)
        self.known_categories = known_categories
        self.training_ranges = training_ranges
        self.numeric = [c for c in self.features if c in config.NUMERIC_COLUMNS]
        self.categorical = [c for c in self.features if c in config.CATEGORICAL_COLUMNS]

    # --- Construction ------------------------------------------------------------
    @classmethod
    def train(cls, X: pd.DataFrame, y, params: dict, threshold: float,
              kind: str = "hist_gradient_boosting", feature_set: str = "main"):
        """Fit the model and remember what "normal" input looked like in training."""
        cols = config.FEATURE_SETS[feature_set]
        model = make_model(kind, cols).set_params(**{f"clf__{k}": v for k, v in params.items()})
        model.fit(X[cols], np.asarray(y))
        known = {c: set(X[c].dropna().astype(str)) for c in cols if c in config.CATEGORICAL_COLUMNS}
        ranges = {c: (float(X[c].min()), float(X[c].max()))
                  for c in cols if c in config.NUMERIC_COLUMNS}
        return cls(model, cols, threshold, known, ranges)

    @classmethod
    def from_frozen_settings(cls, key: str = "hgb_main"):
        """Re-create the final model exactly as evaluated in Phase 4.

        Reads the frozen hyperparameters and threshold from results/metrics.json
        and re-fits on the full development set (deterministic, random_state=42).
        """
        metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
        s = metrics["phase4_test"]["frozen_settings"][key]
        dev = data.load_split("train")
        return cls.train(dev, dev[config.TARGET], s["params"], s["threshold"],
                         kind=s["kind"], feature_set=s["feature_set"])

    # --- Validation --------------------------------------------------------------
    def validate(self, records):
        """Return (clean DataFrame, per-row warnings). Raise on unusable input."""
        df = _to_frame(records, self.features)
        problems = []
        warnings = [[] for _ in range(len(df))]
        clean = pd.DataFrame(index=df.index)

        for col in self.numeric:
            lo, hi = config.NUMERIC_RANGES[col]
            tlo, thi = self.training_ranges[col]
            values = []
            for i, v in enumerate(df[col]):
                if _is_missing(v):
                    problems.append(f"row {i}: '{col}' is missing ({v!r}); a number is required")
                    values.append(np.nan)
                    continue
                if isinstance(v, bool) or not isinstance(v, (numbers.Number, str)):
                    problems.append(f"row {i}: '{col}' must be a number, got {v!r}")
                    values.append(np.nan)
                    continue
                try:
                    x = float(v)
                except ValueError:
                    problems.append(f"row {i}: '{col}' must be a number, got {v!r}")
                    values.append(np.nan)
                    continue
                if not math.isfinite(x):
                    problems.append(f"row {i}: '{col}' must be a finite number, got {v!r}")
                elif (lo is not None and x < lo) or (hi is not None and x > hi):
                    rng = f"[{lo if lo is not None else '-inf'}, {hi if hi is not None else 'inf'}]"
                    problems.append(f"row {i}: '{col}' = {x:g} is outside the allowed range {rng}")
                elif x < tlo or x > thi:
                    warnings[i].append(f"'{col}' = {x:g} is outside the training range "
                                       f"[{tlo:g}, {thi:g}]; prediction is an extrapolation")
                values.append(x)
            clean[col] = values

        for col in self.categorical:
            values = []
            for i, v in enumerate(df[col]):
                if _is_missing(v):
                    warnings[i].append(f"'{col}' is missing ({v!r}); treated as 'Missing'")
                    values.append(np.nan)
                elif not isinstance(v, str):
                    problems.append(f"row {i}: '{col}' must be text, got {v!r}")
                    values.append(np.nan)
                else:
                    s = v.strip()
                    if s not in self.known_categories[col]:
                        warnings[i].append(f"'{col}' = {s!r} was never seen in training; "
                                           "treated as an infrequent category")
                    values.append(s)
            clean[col] = pd.Series(values, index=df.index, dtype=object)

        if problems:
            raise InputValidationError(problems)

        extra = [c for c in df.columns if c not in self.features]
        if extra:
            for w in warnings:
                w.append(f"ignored field(s) not used by the model: {extra}")
        return clean[self.features], warnings

    # --- Prediction --------------------------------------------------------------
    def predict(self, records) -> pd.DataFrame:
        """Validate, then return probability, label and warnings for each row."""
        X, warnings = self.validate(records)
        prob = self.model.predict_proba(X)[:, 1]
        pred = (prob >= self.threshold).astype(int)
        return pd.DataFrame({
            "probability_over_50k": prob,
            "prediction": [LABELS[p] for p in pred],
            "warnings": ["; ".join(w) for w in warnings],
        })


def predict(records, predictor: IncomePredictor = None) -> pd.DataFrame:
    """Convenience wrapper: build the final model once, then predict."""
    global _DEFAULT
    if predictor is None:
        if _DEFAULT is None:
            _DEFAULT = IncomePredictor.from_frozen_settings()
        predictor = _DEFAULT
    return predictor.predict(records)


_DEFAULT = None
