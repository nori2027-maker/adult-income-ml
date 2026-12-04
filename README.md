# adult-income-ml

Predict whether a person's annual income exceeds $50K from 1994 U.S. Census
data ([UCI Adult / Census Income](https://archive.ics.uci.edu/dataset/2/adult)).
The project compares two non-AI baselines with two machine-learning models,
evaluates them only on held-out data, and analyzes where they fail.

Course project for MIT 15.561 (HW4: AI-Assisted Machine Learning Project).

> Status: work in progress. Phases 0–4 are complete: data, exploratory
> analysis, baselines, model training with CV, and the one-time test-set
> evaluation. Final model: gradient boosting (HGB), test F1 0.724.

## Repository layout

```
src/adult_ml/      library code (config, data loading/validation, ...)
scripts/           one script per phase; run them in order
results/           metrics.json (all numbers) and figures/ (all plots)
docs/decisions.md  every design decision and the reason for it
data/raw/          downloaded data (not committed)
```

## Reproducing the results

Requires Python 3.12. All randomness uses `random_state=42`.

```bash
# 1. Create and activate a virtual environment (any location works)
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Phase 0: download, verify (SHA-256), and validate the data
python scripts/00_download_data.py

# 4. Phase 1: exploratory analysis (development set only)
python scripts/01_eda.py

# 5. Phase 2: non-AI baselines scored with 5-fold CV (development set only)
python scripts/02_baselines.py

# 6. Phase 3: tune 2 models x 3 feature sets with 5-fold CV (a few minutes)
python scripts/03_models.py

# 7. Phase 3b: HGB main vs. no_relationship by sex (out-of-fold, CV only)
python scripts/03b_cv_fairness.py

# 8. Phase 4: score the frozen models on the held-out test set
python scripts/04_test_eval.py

# Unit tests (no data download needed)
python -m pytest -q tests
```

| Step | Writes |
|---|---|
| 3 | `phase0_data` in `results/metrics.json`. Stops with an error if the files do not match the pinned checksums. |
| 4 | `phase1_eda` in `results/metrics.json`, and `results/figures/eda_01` to `eda_08` |
| 5 | `phase2_baselines` in `results/metrics.json`, and `results/figures/baselines_cv.png` |
| 6 | `phase3_models` in `results/metrics.json`, and `results/figures/models_*.png` |
| 7 | `phase3b_cv_fairness` in `results/metrics.json`, and `results/figures/cv_fairness_by_sex.png` |
| 8 | `phase4_test` in `results/metrics.json`, and `results/figures/test_*.png` |

Steps 6–8 must run in order: step 7 and step 8 read the hyperparameters and
thresholds that step 6 chose.

Every number reproduces exactly, except training times (`fit_seconds_mean`,
`predict_seconds_mean`), which depend on your hardware.

> Windows note: if `pip install` fails with a "No such file or directory" error,
> your project path is probably too long. Create the virtual environment at a
> shorter path (for example `C:\venvs\adult-income-ml`) and run the same commands.

## Data

- Source: UCI Machine Learning Repository, dataset 2, licensed CC BY 4.0.
- Development set: `adult.data`, 32,561 rows. Held-out test set: `adult.test`,
  16,281 rows. The test set is used only once, for the final evaluation.

No API keys or other secrets are needed or stored in this repository.
