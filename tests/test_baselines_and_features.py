"""Unit tests for the baselines and the preprocessing pipeline (no data download needed)."""
import numpy as np
import pandas as pd
import pytest

from adult_ml import config, features
from adult_ml.baselines import ConsideredRule, EducationRule, MajorityBaseline


def make_rows(**overrides):
    row = {
        "age": 40, "workclass": "Private", "education_num": 10,
        "marital_status": "Never-married", "occupation": "Sales",
        "relationship": "Not-in-family", "capital_gain": 0, "capital_loss": 0,
        "hours_per_week": 40, "native_country": "United-States",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_majority_never_predicts_positive():
    X = pd.concat([make_rows(), make_rows(education_num=16)])
    assert MajorityBaseline().fit(X).predict(X).tolist() == [0, 0]


@pytest.mark.parametrize("edu, expected", [(12, 0), (13, 1), (16, 1)])
def test_education_rule_cutoff(edu, expected):
    X = make_rows(education_num=edu)
    assert EducationRule().fit(X).predict(X)[0] == expected


@pytest.mark.parametrize("overrides, expected", [
    ({}, 0),                                                             # nothing
    ({"marital_status": "Married-civ-spouse"}, 0),                      # married, no degree
    ({"education_num": 13}, 0),                                          # degree, not married
    ({"marital_status": "Married-civ-spouse", "education_num": 13}, 1),  # both
    ({"marital_status": "Married-spouse-absent", "education_num": 13}, 0),
    ({"capital_gain": 1}, 1),                                            # any capital gain
    ({"marital_status": np.nan, "capital_gain": np.nan}, 0),            # missing -> no
])
def test_considered_rule(overrides, expected):
    X = make_rows(**overrides)
    assert ConsideredRule().fit(X).predict(X)[0] == expected


def test_rule_rejects_missing_columns():
    with pytest.raises(ValueError):
        ConsideredRule().fit(make_rows().drop(columns=["capital_gain"]))


def test_predict_proba_shape_and_values():
    X = make_rows(capital_gain=5000)
    proba = ConsideredRule().fit(X).predict_proba(X)
    assert proba.shape == (1, 2) and proba[0].tolist() == [0.0, 1.0]


def test_preprocessor_handles_missing_and_unseen_categories():
    rng = np.random.default_rng(config.RANDOM_STATE)
    train = pd.concat([make_rows(age=int(a)) for a in rng.integers(20, 60, 50)],
                      ignore_index=True)
    pre = features.make_preprocessor(config.MODEL_FEATURES).fit(train)
    weird = make_rows(workclass="Space-agency", occupation=np.nan, age=np.nan)
    out = pre.transform(weird)
    assert out.shape[1] == len(pre.get_feature_names_out())
    assert np.isfinite(out).all()


def test_preprocessor_rejects_unknown_feature_name():
    with pytest.raises(ValueError):
        features.make_preprocessor(["age", "salary"])
