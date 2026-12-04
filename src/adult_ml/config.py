"""Project-wide constants: paths, random seed, data source, and column schema.

Every design choice encoded here is explained in docs/decisions.md.
"""
from pathlib import Path

RANDOM_STATE = 42

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS_PATH = RESULTS / "metrics.json"

# --- Data source -------------------------------------------------------------
# UCI Machine Learning Repository, dataset id 2 (CC BY 4.0).
DATA_URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
# Only these members are extracted from the zip.
DATA_FILES = ("adult.data", "adult.test", "adult.names")
# SHA-256 of each extracted file, pinned after the first verified download.
# A mismatch means the upstream file changed and results may not reproduce.
EXPECTED_SHA256 = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
    "adult.names": "c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a",
}

# --- Schema ------------------------------------------------------------------
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]
NUMERIC_COLUMNS = [
    "age", "fnlwgt", "education_num", "capital_gain", "capital_loss",
    "hours_per_week",
]
CATEGORICAL_COLUMNS = [
    "workclass", "education", "marital_status", "occupation", "relationship",
    "race", "sex", "native_country",
]
TARGET_RAW = "income"
TARGET = "target"  # 1 if income > 50K, else 0
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"

# Documented row counts of the official UCI split.
EXPECTED_ROWS = {"train": 32561, "test": 16281}

# Plausible ranges for numeric columns; values outside are flagged as invalid.
NUMERIC_RANGES = {
    "age": (0, 120),
    "fnlwgt": (0, None),
    "education_num": (1, 16),
    "capital_gain": (0, 99999),
    "capital_loss": (0, None),
    "hours_per_week": (1, 99),
}

# --- Feature selection (see docs/decisions.md, D4-D6) ------------------------
# Not used as model inputs at all.
DROPPED_COLUMNS = ["fnlwgt", "education"]
# Kept in the data for fairness analysis only, never fed to models.
FAIRNESS_ONLY_COLUMNS = ["sex", "race"]
# Removed in the "no capital" ablation model.
CAPITAL_COLUMNS = ["capital_gain", "capital_loss"]

MODEL_FEATURES = [
    c for c in COLUMNS
    if c not in DROPPED_COLUMNS + FAIRNESS_ONLY_COLUMNS + [TARGET_RAW]
]
MODEL_FEATURES_NO_CAPITAL = [c for c in MODEL_FEATURES if c not in CAPITAL_COLUMNS]

# Removed in the "no relationship" fairness ablation (see D16): `relationship`
# values Husband/Wife act as a proxy for sex. `marital_status` is kept.
PROXY_COLUMNS = ["relationship"]
MODEL_FEATURES_NO_RELATIONSHIP = [c for c in MODEL_FEATURES if c not in PROXY_COLUMNS]

# Named feature sets compared in Phases 3-5.
FEATURE_SETS = {
    "main": MODEL_FEATURES,
    "no_capital": MODEL_FEATURES_NO_CAPITAL,
    "no_relationship": MODEL_FEATURES_NO_RELATIONSHIP,
}
