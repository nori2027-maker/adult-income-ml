"""Phase 5: where does the final model fail? (test set, model and threshold unchanged)

The final model is re-created with the frozen Phase 4 settings through the
safe predict() path, and its test-set F1 is checked against Phase 4 so the
analysis is guaranteed to describe the same predictions.

Usage:
    python scripts/05_failure_analysis.py

Writes results/figures/failure_by_*.png, results/errors_sample.csv and the
"phase5_failure" section of results/metrics.json.
"""
import json
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from adult_ml import config, data, results_io
from adult_ml.plotting import AQUA, BLUE, ORANGE, TEXT_SECONDARY, apply_style, save
from adult_ml.predict import IncomePredictor

MIN_POSITIVES = 30   # groups with fewer actual >50K are flagged "too few to judge" (D24)
N_BOOTSTRAP = 500
N_ERRORS = 10

EDU_GROUPS = {**{i: "1-8 No HS diploma" for i in range(1, 9)},
              9: "9 HS-grad", 10: "10 Some-college", 11: "11-12 Associate",
              12: "11-12 Associate", 13: "13 Bachelors", 14: "14 Masters",
              15: "15-16 Prof-school/Doctorate", 16: "15-16 Prof-school/Doctorate"}


def dimensions(df: pd.DataFrame) -> dict:
    """Group label per row for each dimension; ordered dims keep their natural order."""
    age = pd.cut(df["age"], [16, 24, 34, 44, 54, 64, 120],
                 labels=["17-24", "25-34", "35-44", "45-54", "55-64", "65+"])
    hours = pd.cut(df["hours_per_week"], [0, 19, 34, 40, 49, 59, 99],
                   labels=["1-19", "20-34", "35-40", "41-49", "50-59", "60+"])
    return {
        "age_group": (age.astype(str), list(age.cat.categories)),
        "education": (df["education_num"].map(EDU_GROUPS),
                      list(dict.fromkeys(EDU_GROUPS.values()))),
        "occupation": (df["occupation"].fillna("Missing").astype(str), None),
        "hours_per_week": (hours.astype(str), list(hours.cat.categories)),
        "race": (df["race"].astype(str), None),
    }


def group_table(y, pred, groups, order, rng) -> pd.DataFrame:
    rows = []
    for g in (order or sorted(groups.unique())):
        m = (groups == g).to_numpy()
        yg, pg = y[m], pred[m]
        n_pos = int(yg.sum())
        f1 = f1_score(yg, pg, zero_division=0)
        idx = rng.integers(0, m.sum(), size=(N_BOOTSTRAP, m.sum()))
        boot = [f1_score(yg[i], pg[i], zero_division=0) for i in idx]
        rows.append({
            "group": g, "n": int(m.sum()), "n_positive": n_pos,
            "actual_positive_rate": round(float(yg.mean()), 4),
            "selection_rate": round(float(pg.mean()), 4),
            "precision": round(float(precision_score(yg, pg, zero_division=0)), 4),
            "recall": round(float(recall_score(yg, pg, zero_division=0)), 4),
            "f1": round(float(f1), 4),
            "f1_95ci": [round(float(np.percentile(boot, 2.5)), 4),
                        round(float(np.percentile(boot, 97.5)), 4)],
            "enough_data": n_pos >= MIN_POSITIVES,
        })
    t = pd.DataFrame(rows)
    if order is None:  # unordered dims: sort by F1 so the weakest groups stand out
        t = t.sort_values("f1", ascending=False, kind="stable").reset_index(drop=True)
    return t


def plot_dimension(name, t, overall_f1):
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(t) + 1.6))
    yy = np.arange(len(t))[::-1]
    for col, color, marker, label in [("precision", BLUE, "o", "Precision"),
                                      ("recall", ORANGE, "s", "Recall"),
                                      ("f1", AQUA, "D", "F1")]:
        ax.scatter(t[col], yy, color=color, marker=marker, s=46, label=label, zorder=3,
                   edgecolors="white", linewidths=1)
    for yi, (_, r) in zip(yy, t.iterrows()):
        lo, hi = r["f1_95ci"]
        ax.plot([lo, hi], [yi, yi], color=AQUA, lw=1.2, alpha=0.6, zorder=2)
        note = f"n={r['n']:,}, >50K={r['n_positive']:,}"
        if not r["enough_data"]:
            note += "  (too few to judge)"
        ax.text(1.02, yi, note, va="center", fontsize=7.5, color=TEXT_SECONDARY,
                transform=ax.get_yaxis_transform())
    ax.axvline(overall_f1, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.set_yticks(yy, t["group"])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Score on the test set (line = F1 95% CI; dashed = overall F1 {overall_f1:.4f})")
    ax.set_title(f"Final model by {name}")
    ax.legend(loc="lower left", fontsize=8, ncols=3)
    return save(fig, f"failure_by_{name}")


def main() -> int:
    phase4 = results_io.load_metrics().get("phase4_test")
    if phase4 is None:
        print("ERROR: run scripts/04_test_eval.py first.", file=sys.stderr)
        return 1
    try:
        predictor = IncomePredictor.from_frozen_settings("hgb_main")
        test = data.load_split("test")
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out = predictor.predict(test[config.MODEL_FEATURES])
    prob = out["probability_over_50k"].to_numpy()
    pred = (out["prediction"] == config.POSITIVE_LABEL).astype(int).to_numpy()
    y = test[config.TARGET].to_numpy()

    overall_f1 = f1_score(y, pred)
    expected = phase4["results"]["hgb_main"]["test"]["f1"]
    if abs(overall_f1 - expected) > 1e-4:
        print(f"ERROR: F1 {overall_f1:.4f} does not match Phase 4 ({expected}).", file=sys.stderr)
        return 1

    # 1. Subgroup performance --------------------------------------------------
    apply_style()
    rng = np.random.default_rng(config.RANDOM_STATE)
    tables, figures, weakest = {}, {}, []
    for name, (groups, order) in dimensions(test).items():
        t = group_table(y, pred, groups, order, rng)
        tables[name] = t.to_dict(orient="records")
        figures[f"failure_by_{name}"] = plot_dimension(name, t, overall_f1)
        for r in t[t["enough_data"]].to_dict(orient="records"):
            weakest.append({"dimension": name, **r})
        print(f"\n[{name}]")
        print(t[["group", "n", "n_positive", "precision", "recall", "f1"]].to_string(index=False))

    weakest = sorted(weakest, key=lambda r: r["f1"])[:8]
    print("\nWeakest groups by F1 (>= %d actual >50K):" % MIN_POSITIVES)
    for r in weakest:
        print(f"  {r['dimension']:15s} {r['group']:28s} F1 {r['f1']:.3f}  "
              f"P {r['precision']:.3f}  R {r['recall']:.3f}  base rate {r['actual_positive_rate']:.3f}")

    # 2. Most confident errors -----------------------------------------------------
    frame = test.drop(columns=[config.TARGET]).copy()
    frame.insert(0, "test_row", np.arange(len(test)))
    frame["probability_over_50k"] = prob.round(4)
    frame["predicted"] = np.where(pred == 1, config.POSITIVE_LABEL, config.NEGATIVE_LABEL)
    fp = frame[(pred == 1) & (y == 0)].nlargest(N_ERRORS, "probability_over_50k")
    fn = frame[(pred == 0) & (y == 1)].nsmallest(N_ERRORS, "probability_over_50k")
    fp.insert(1, "error_type", "confident false positive (predicted >50K, actually <=50K)")
    fn.insert(1, "error_type", "confident false negative (predicted <=50K, actually >50K)")
    errors = pd.concat([fp, fn]).rename(columns={config.TARGET_RAW: "actual"})
    errors_path = config.RESULTS / "errors_sample.csv"
    try:
        errors.to_csv(errors_path, index=False)
    except PermissionError:
        print(f"ERROR: cannot write {errors_path.name}. Is it open in another program "
              "(for example Excel)? Close it and run this script again.", file=sys.stderr)
        return 1
    print(f"\nWrote {errors_path.relative_to(config.ROOT)} ({len(errors)} rows)")

    # Counts quoted on the web page about the 20 confident errors (D26).
    has_capital = (errors["capital_gain"] > 0) | (errors["capital_loss"] > 0)
    top_fp = fp.iloc[0]
    fn_low_hours = fn[fn["hours_per_week"] < 20]["hours_per_week"]
    error_traits = {
        "false_positives": {
            "n": int(len(fp)),
            "married_men_husband": int((fp["relationship"] == "Husband").sum()),
            "exec_or_prof_job": int(fp["occupation"].isin(
                ["Exec-managerial", "Prof-specialty"]).sum()),
            "masters_or_higher": int((fp["education_num"] >= 14).sum()),
            "any_capital_gain_or_loss": int(has_capital.loc[fp.index].sum()),
            "most_confident": {
                "education": str(top_fp["education"]),
                "capital_gain": int(top_fp["capital_gain"]),
                "capital_loss": int(top_fp["capital_loss"]),
                "hours_per_week": int(top_fp["hours_per_week"]),
                "probability_over_50k": float(top_fp["probability_over_50k"]),
            },
        },
        "false_negatives": {
            "n": int(len(fn)),
            "age_30_or_younger": int((fn["age"] <= 30).sum()),
            "never_married": int((fn["marital_status"] == "Never-married").sum()),
            "no_bachelors_degree": int((fn["education_num"] < 13).sum()),
            "any_capital_gain": int((fn["capital_gain"] > 0).sum()),
            "under_20_hours": int(len(fn_low_hours)),
            "under_20_hours_range": [int(fn_low_hours.min()), int(fn_low_hours.max())]
            if len(fn_low_hours) else None,
        },
    }
    print(json.dumps(error_traits, indent=1))

    results_io.update_metrics("phase5_failure", {
        "error_traits": error_traits,
        "input_validation_allowed_ranges": {
            c: list(r) for c, r in config.NUMERIC_RANGES.items()
            if c in config.MODEL_FEATURES},
        "data": "held-out test set; final model and threshold unchanged from Phase 4",
        "check_f1_matches_phase4": round(float(overall_f1), 4),
        "min_positives_to_judge": MIN_POSITIVES,
        "f1_ci": {"method": "95% percentile bootstrap within each group",
                  "n_resamples": N_BOOTSTRAP, "random_state": config.RANDOM_STATE},
        "by_group": tables,
        "weakest_groups_by_f1": weakest,
        "errors_sample": {
            "path": "results/errors_sample.csv",
            "n_false_positive": int(len(fp)), "n_false_negative": int(len(fn)),
            "fp_probability_range": [float(fp["probability_over_50k"].min()),
                                     float(fp["probability_over_50k"].max())],
            "fn_probability_range": [float(fn["probability_over_50k"].min()),
                                     float(fn["probability_over_50k"].max())],
            "total_false_positives": int(((pred == 1) & (y == 0)).sum()),
            "total_false_negatives": int(((pred == 0) & (y == 1)).sum()),
        },
        "figures": figures,
    })
    print("\n".join(figures.values()))
    print(f"Wrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
