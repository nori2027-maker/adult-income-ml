"""Unexpected-input tests for predict() (docs/decisions.md, D25).

Most tests train a tiny model on synthetic rows, so they run in seconds
without downloading data. The last test re-creates the real final model and
is skipped if the data has not been downloaded.
"""
import json

import numpy as np
import pandas as pd
import pytest

from adult_ml import config
from adult_ml.predict import IncomePredictor, InputValidationError

VALID = {
    "age": 39, "workclass": "Private", "education_num": 13,
    "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Husband", "capital_gain": 0, "capital_loss": 0,
    "hours_per_week": 45, "native_country": "United-States",
}


@pytest.fixture(scope="module")
def predictor():
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = 300
    X = pd.DataFrame({
        "age": rng.integers(17, 91, n),
        "workclass": rng.choice(["Private", "Self-emp-not-inc", "Local-gov"], n),
        "education_num": rng.integers(1, 17, n),
        "marital_status": rng.choice(["Married-civ-spouse", "Never-married", "Divorced"], n),
        "occupation": rng.choice(["Exec-managerial", "Sales", "Craft-repair"], n),
        "relationship": rng.choice(["Husband", "Wife", "Not-in-family"], n),
        "capital_gain": rng.choice([0, 0, 0, 5000], n),
        "capital_loss": np.zeros(n, dtype=int),
        "hours_per_week": rng.integers(1, 100, n),
        "native_country": rng.choice(["United-States", "Mexico"], n),
    })
    y = ((X["education_num"] >= 13) & (X["marital_status"] == "Married-civ-spouse")).astype(int)
    params = {"learning_rate": 0.1, "max_iter": 20, "max_leaf_nodes": 15}
    return IncomePredictor.train(X, y, params, threshold=0.5)


def row(**overrides):
    r = dict(VALID)
    r.update(overrides)
    return r


def problems_of(predictor, records):
    with pytest.raises(InputValidationError) as exc:
        predictor.predict(records)
    return " | ".join(exc.value.problems)


# --- Normal input ---------------------------------------------------------------
def test_valid_record(predictor):
    out = predictor.predict(row())
    assert len(out) == 1
    assert 0.0 <= out.loc[0, "probability_over_50k"] <= 1.0
    assert out.loc[0, "prediction"] in {">50K", "<=50K"}
    assert out.loc[0, "warnings"] == ""


def test_accepts_list_and_dataframe(predictor):
    records = [row(), row(age=25)]
    a = predictor.predict(records)
    b = predictor.predict(pd.DataFrame(records))
    assert len(a) == 2
    np.testing.assert_allclose(a["probability_over_50k"], b["probability_over_50k"])


def test_numeric_strings_and_whitespace_are_accepted(predictor):
    a = predictor.predict(row())
    b = predictor.predict(row(age="39", workclass="  Private "))
    assert b.loc[0, "warnings"] == ""
    assert a.loc[0, "probability_over_50k"] == pytest.approx(b.loc[0, "probability_over_50k"])


# --- Missing fields ----------------------------------------------------------------
def test_missing_field_is_named(predictor):
    r = row()
    del r["hours_per_week"]
    assert "hours_per_week" in problems_of(predictor, r)


def test_missing_field_in_one_row_names_the_row(predictor):
    bad = row()
    del bad["occupation"]
    msg = problems_of(predictor, [row(), bad])
    assert "row 1" in msg and "occupation" in msg


def test_missing_column_in_dataframe(predictor):
    df = pd.DataFrame([row()]).drop(columns=["age"])
    assert "age" in problems_of(predictor, df)


# --- Wrong types -------------------------------------------------------------------
def test_text_in_numeric_field(predictor):
    msg = problems_of(predictor, row(age="abc"))
    assert "'age' must be a number" in msg and "abc" in msg


@pytest.mark.parametrize("value", [True, [39], {"v": 39}])
def test_non_numeric_types_in_numeric_field(predictor, value):
    assert "'age' must be a number" in problems_of(predictor, row(age=value))


def test_number_in_categorical_field(predictor):
    assert "'workclass' must be text" in problems_of(predictor, row(workclass=5))


# --- Out-of-range values -----------------------------------------------------------
@pytest.mark.parametrize("field, value", [
    ("age", -5), ("age", 150), ("hours_per_week", 200), ("hours_per_week", 0),
    ("education_num", 0), ("education_num", 17), ("capital_gain", -1),
])
def test_out_of_range_is_rejected(predictor, field, value):
    msg = problems_of(predictor, row(**{field: value}))
    assert field in msg and "outside the allowed range" in msg


@pytest.mark.parametrize("value", [float("inf"), float("nan"), None, "?", ""])
def test_missing_or_non_finite_numeric_is_rejected(predictor, value):
    msg = problems_of(predictor, row(age=value))
    assert "'age'" in msg


def test_outside_training_range_warns_but_predicts(predictor):
    # Allowed (0-120) but older than anyone in the synthetic training data (17-90).
    out = predictor.predict(row(age=110))
    assert "outside the training range" in out.loc[0, "warnings"]


# --- Unseen categories and "?" -------------------------------------------------------
def test_unseen_category_is_handled_safely(predictor):
    out = predictor.predict(row(workclass="Space-agency"))
    assert 0.0 <= out.loc[0, "probability_over_50k"] <= 1.0
    assert "never seen in training" in out.loc[0, "warnings"]


@pytest.mark.parametrize("value", ["?", " ? ", None, np.nan, ""])
def test_question_mark_in_categorical_means_missing(predictor, value):
    out = predictor.predict(row(occupation=value))
    assert 0.0 <= out.loc[0, "probability_over_50k"] <= 1.0
    assert "treated as 'Missing'" in out.loc[0, "warnings"]


# --- Other edge cases -----------------------------------------------------------------
def test_all_problems_are_reported_together(predictor):
    msg = problems_of(predictor, row(age="abc", hours_per_week=200, workclass=5))
    assert "'age'" in msg and "hours_per_week" in msg and "workclass" in msg


@pytest.mark.parametrize("records", [[], pd.DataFrame(), "age=39", 42, [1, 2]])
def test_unusable_containers(predictor, records):
    with pytest.raises(InputValidationError):
        predictor.predict(records)


def test_extra_fields_are_ignored(predictor):
    a = predictor.predict(row())
    b = predictor.predict(row(sex="Female", race="Black", fnlwgt=123456))
    assert a.loc[0, "probability_over_50k"] == pytest.approx(b.loc[0, "probability_over_50k"])
    assert "ignored field" in b.loc[0, "warnings"] and "sex" in b.loc[0, "warnings"]


# --- Real final model (needs the downloaded data) -----------------------------------------
@pytest.mark.skipif(not (config.DATA_RAW / "adult.data").exists()
                    or not config.METRICS_PATH.exists(),
                    reason="data not downloaded / pipeline not run")
def test_final_model_reproduces_phase4_test_f1():
    from sklearn.metrics import f1_score
    from adult_ml import data

    phase4 = json.loads(config.METRICS_PATH.read_text(encoding="utf-8")).get("phase4_test")
    if phase4 is None:
        pytest.skip("Phase 4 has not been run")
    p = IncomePredictor.from_frozen_settings()
    test = data.load_split("test")
    out = p.predict(test[config.MODEL_FEATURES])
    pred = (out["prediction"] == ">50K").astype(int)
    assert f1_score(test[config.TARGET], pred) == pytest.approx(
        phase4["results"]["hgb_main"]["test"]["f1"], abs=1e-4)
