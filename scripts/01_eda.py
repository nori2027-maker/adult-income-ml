"""Phase 1: exploratory data analysis on the DEVELOPMENT set only.

The held-out test set is not loaded here (see docs/decisions.md, D17).

Usage:
    python scripts/01_eda.py

Writes figures to results/figures/eda_*.png and the "phase1_eda" section of
results/metrics.json.
"""
import sys

import _bootstrap  # noqa: F401  (adds src/ to sys.path)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adult_ml import config, data, results_io
from adult_ml.plotting import (BLUE, CLASS_COLORS, CLASS_NAMES, TEXT_SECONDARY,
                               apply_style, save)

MISSING = "Missing"


def rate_table(df: pd.DataFrame, col: str, value: pd.Series) -> pd.DataFrame:
    """Mean of `value` and row count for each category of `col`."""
    groups = df[col].fillna(MISSING)
    out = pd.DataFrame({"n": groups.value_counts(), "rate": value.groupby(groups).mean()})
    return out.sort_values("rate")


def to_dict(table: pd.DataFrame) -> dict:
    return {str(k): {"n": int(r.n), "rate": round(float(r.rate), 4)}
            for k, r in table.iterrows()}


def rate_barh(ax, table, title, reference=None, reference_label=None, xlabel="Share >50K"):
    """Horizontal bars of a rate per category, labelled with value and n."""
    y = np.arange(len(table))
    ax.barh(y, table["rate"], color=BLUE, height=0.7)
    ax.set_yticks(y, table.index)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    for yi, (rate, n) in enumerate(zip(table["rate"], table["n"])):
        ax.text(rate + 0.015, yi, f"{rate:.0%}  (n={n:,})", va="center",
                fontsize=8, color=TEXT_SECONDARY, zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    if reference is not None:
        ax.axvline(reference, color=TEXT_SECONDARY, linestyle="--", linewidth=1, zorder=2)
        xlabel = f"{xlabel}   (dashed line = {reference_label} {reference:.0%})"
    ax.set_title(title)
    ax.set_xlabel(xlabel)


def main() -> int:
    try:
        df = data.load_split("train")
    except data.DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    apply_style()
    y = df[config.TARGET]
    overall = float(y.mean())
    figures, metrics = {}, {"split": "train (development set only)", "n_rows": int(len(df))}

    # 1. Class balance ----------------------------------------------------------
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.barh([CLASS_NAMES[0], CLASS_NAMES[1]], counts.values,
            color=[CLASS_COLORS[0], CLASS_COLORS[1]], height=0.6)
    for i, c in enumerate(counts.values):
        ax.text(c + 300, i, f"{c:,} ({c / len(df):.1%})", va="center", fontsize=9)
    ax.set_xlim(0, counts.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_title("Class balance (development set)")
    ax.set_xlabel("Number of people")
    figures["class_balance"] = save(fig, "eda_01_class_balance")
    metrics["class_counts"] = {CLASS_NAMES[k]: int(v) for k, v in counts.items()}
    metrics["majority_class_accuracy"] = round(1 - overall, 4)

    # 2. Positive rate by categorical feature ------------------------------------
    cat_cols = ["marital_status", "relationship", "workclass", "occupation"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    metrics["positive_rate_by_category"] = {}
    for ax, col in zip(axes.ravel(), cat_cols):
        t = rate_table(df, col, y)
        rate_barh(ax, t, col, overall, "overall")
        metrics["positive_rate_by_category"][col] = to_dict(t)
    fig.suptitle("Share earning >50K by category", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["positive_rate_by_category"] = save(fig, "eda_02_positive_rate_by_category")

    # 3. Positive rate by education level ----------------------------------------
    edu = (df.groupby("education_num")
             .agg(n=(config.TARGET, "size"), rate=(config.TARGET, "mean"),
                  label=("education", "first")))
    edu_plot = edu.set_index(
        pd.Index([f"{int(i)}  {l}" for i, l in zip(edu.index, edu["label"])]))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    rate_barh(ax, edu_plot, "Share earning >50K by education_num", overall, "overall")
    fig.tight_layout()
    figures["positive_rate_by_education"] = save(fig, "eda_03_positive_rate_by_education")
    metrics["positive_rate_by_education_num"] = {
        str(int(k)): {"education": r.label, "n": int(r.n), "rate": round(float(r.rate), 4)}
        for k, r in edu.iterrows()}

    # 4. Numeric features by class ----------------------------------------------
    num_cols = [("age", np.arange(17, 92, 3), "Age (years)"),
                ("hours_per_week", np.arange(0, 101, 4), "Hours per week")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    metrics["numeric_median_by_class"] = {}
    for ax, (col, bins, xlabel) in zip(axes, num_cols):
        for cls in (0, 1):
            ax.hist(df.loc[y == cls, col], bins=bins, density=True, histtype="step",
                    linewidth=2, color=CLASS_COLORS[cls], label=CLASS_NAMES[cls])
        ax.set_title(col)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend()
        metrics["numeric_median_by_class"][col] = {
            CLASS_NAMES[c]: float(df.loc[y == c, col].median()) for c in (0, 1)}
    fig.suptitle("Distribution by class", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["numeric_by_class"] = save(fig, "eda_04_numeric_by_class")

    # 5. Capital gain / loss: sparsity, top-coding, signal -------------------------
    gain, loss = df["capital_gain"], df["capital_loss"]
    capital_group = np.select([gain > 0, loss > 0], ["capital_gain > 0", "capital_loss > 0"],
                              "both = 0")
    cap = pd.DataFrame({"g": capital_group, "y": y})
    cap_t = cap.groupby("g")["y"].agg(n="size", rate="mean").sort_values("rate")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), width_ratios=[1, 1.3])
    rate_barh(axes[0], cap_t, "Share >50K by capital status", overall, "overall")
    nz = df[gain > 0]
    bins = np.logspace(np.log10(100), np.log10(100000), 30)
    for cls in (0, 1):
        axes[1].hist(nz.loc[nz[config.TARGET] == cls, "capital_gain"], bins=bins,
                     histtype="step", linewidth=2, color=CLASS_COLORS[cls],
                     label=CLASS_NAMES[cls])
    axes[1].set_xscale("log")
    axes[1].set_title("capital_gain where > 0 (log scale)")
    axes[1].set_xlabel("capital_gain ($)")
    axes[1].set_ylabel("Number of people")
    axes[1].legend()
    n_top = int((gain == 99999).sum())
    axes[1].text(99999, n_top + 15, f"{n_top} rows\ntop-coded\nat 99,999",
                 ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout()
    figures["capital"] = save(fig, "eda_05_capital")
    metrics["capital"] = {
        "share_capital_gain_zero": round(float((gain == 0).mean()), 4),
        "share_capital_loss_zero": round(float((loss == 0).mean()), 4),
        "share_both_zero": round(float(((gain == 0) & (loss == 0)).mean()), 4),
        "n_capital_gain_99999": n_top,
        "positive_rate_capital_gain_99999": round(float(y[gain == 99999].mean()), 4),
        "positive_rate_by_group": to_dict(cap_t),
    }

    # 6. Missing values -----------------------------------------------------------
    miss = df[["workclass", "occupation", "native_country"]].isna()
    pattern = miss.apply(
        lambda r: " + ".join(c for c in miss.columns if r[c]) or "no missing", axis=1)
    miss_t = pd.DataFrame({"p": pattern, "y": y}).groupby("p")["y"] \
        .agg(n="size", rate="mean").sort_values("rate")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    rate_barh(ax, miss_t, "Share >50K by missing-value pattern", overall, "overall")
    fig.tight_layout()
    figures["missing"] = save(fig, "eda_06_missing_values")
    metrics["missing_patterns"] = to_dict(miss_t)
    metrics["occupation_missing_and_workclass_missing"] = int(
        (miss["occupation"] & miss["workclass"]).sum())

    # 7. Female share by relationship and marital_status (proxy check, D16) -------
    female = (df["sex"] == "Female").astype(float)
    overall_female = float(female.mean())
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    metrics["female_share"] = {"overall": round(overall_female, 4)}
    for ax, col in zip(axes, ["relationship", "marital_status"]):
        t = rate_table(df, col, female)
        rate_barh(ax, t, col, overall_female, "overall", xlabel="Share female")
        metrics["female_share"][col] = to_dict(t)
    fig.suptitle("Share of women in each category: relationship is a near-perfect "
                 "proxy for sex", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["female_share"] = save(fig, "eda_07_female_share_relationship_marital")

    # 8. Positive rate by sex and race (context for fairness analysis) ------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.0), width_ratios=[1, 1.4])
    metrics["positive_rate_by_group"] = {}
    for ax, col in zip(axes, ["sex", "race"]):
        t = rate_table(df, col, y)
        rate_barh(ax, t, col, overall, "overall")
        metrics["positive_rate_by_group"][col] = to_dict(t)
    fig.suptitle("Share earning >50K by sex and race (not model inputs)",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    figures["positive_rate_by_sex_race"] = save(fig, "eda_08_positive_rate_by_sex_race")

    metrics["figures"] = figures
    results_io.update_metrics("phase1_eda", metrics)
    for name, path in figures.items():
        print(f"{name}: {path}")
    print(f"Wrote {config.METRICS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
