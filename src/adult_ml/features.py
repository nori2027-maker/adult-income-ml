"""Preprocessing pipeline shared by the ML models (docs/decisions.md, D5, D18).

- Numeric columns: median imputation (the training data has no missing
  numerics, but prediction-time input might), then optional standard scaling.
- Categorical columns: missing values become the category "Missing" (D5);
  one-hot encoding merges categories seen fewer than MIN_FREQUENCY times into
  an "infrequent" bucket, and maps unseen categories to that bucket instead of
  failing (D18).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

MISSING_CATEGORY = "Missing"
MIN_FREQUENCY = 30  # about 0.1% of the development set


def split_columns(features):
    numeric = [c for c in features if c in config.NUMERIC_COLUMNS]
    categorical = [c for c in features if c in config.CATEGORICAL_COLUMNS]
    unknown = set(features) - set(numeric) - set(categorical)
    if unknown:
        raise ValueError(f"Unknown feature columns: {sorted(unknown)}")
    return numeric, categorical


def make_preprocessor(features, scale_numeric: bool = True) -> ColumnTransformer:
    numeric, categorical = split_columns(features)
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_FREQUENCY,
                                 sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(numeric_steps), numeric), ("cat", categorical_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
