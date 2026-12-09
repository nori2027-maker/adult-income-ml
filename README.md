# adult-income-ml

Predict whether a person's annual income exceeds $50K from 1994 U.S. Census
data ([UCI Adult / Census Income](https://archive.ics.uci.edu/dataset/2/adult)).
The project compares three non-AI baselines with two machine-learning models,
evaluates them once on held-out data, and analyzes where the final model fails
and how it performs for men and women.

Course project for MIT 15.561 (HW4: AI-Assisted Machine Learning Project).

- **Web page:** <https://nori2027-maker.github.io/adult-income-ml/docs/>
  (problem, approach, results, failures, fairness, limitations)
- **Design decisions and reasons:** [`docs/decisions.md`](docs/decisions.md)
- **All numbers:** [`results/metrics.json`](results/metrics.json) ·
  **All figures:** [`results/figures/`](results/figures/)

## Repository layout

```
src/adult_ml/        library code: config, data loading/validation, features,
                     baselines, models, evaluation, safe predict()
scripts/             one script per phase; run them in order (below)
tests/               pytest: baselines, preprocessing, unexpected input to predict()
results/             metrics.json (every number), figures/ (every plot),
                     errors_sample.csv (20 most confident test-set errors)
docs/index.html      the public web page (reads results/metrics.json)
docs/decisions.md    every design decision and the reason for it
index.html           redirects the site root to docs/
data/raw/            the UCI Adult data files (adult.data, adult.test, adult.names)
```

## Reproducing every number and figure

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

# 5. Phase 2: three non-AI baselines scored with 5-fold CV (development set only)
python scripts/02_baselines.py

# 6. Phase 3: tune 2 models x 3 feature sets with 5-fold CV (a few minutes)
python scripts/03_models.py

# 7. Phase 3b: HGB main vs. no_relationship by sex (out-of-fold, CV only)
python scripts/03b_cv_fairness.py

# 8. Phase 4: score the frozen models once on the held-out test set
python scripts/04_test_eval.py

# 9. Phase 5: where the final model fails, and a sample of confident errors
python scripts/05_failure_analysis.py

# Unit tests
python -m pytest -q tests
```

| Step | Writes |
|---|---|
| 3 | `phase0_data` in `results/metrics.json`. Stops with an error if the files do not match the pinned checksums. |
| 4 | `phase1_eda`, and `results/figures/eda_01` to `eda_08` |
| 5 | `phase2_baselines`, and `results/figures/baselines_cv.png` |
| 6 | `phase3_models`, and `results/figures/models_*.png` |
| 7 | `phase3b_cv_fairness`, and `results/figures/cv_fairness_by_sex.png` |
| 8 | `phase4_test`, and `results/figures/test_*.png` |
| 9 | `phase5_failure`, `results/figures/failure_by_*.png`, and `results/errors_sample.csv` |

- Steps 6–9 must run in order, because each step reads the settings chosen by
  the step before it.
- Every number reproduces exactly, except training times (`fit_seconds_mean`,
  `predict_seconds_mean`), which depend on your hardware.
- The unit tests need no data download, except one test that re-creates the
  final model and is skipped until steps 3 and 6–8 have been run.
- If `results/errors_sample.csv` is open in another program (for example
  Excel), step 9 stops and asks you to close it.

> Windows note: if `pip install` fails with a "No such file or directory" error,
> your project path is probably too long. Create the virtual environment at a
> shorter path (for example `C:\venvs\adult-income-ml`) and run the same commands.

## Viewing the web page locally

`docs/index.html` reads every number from `results/metrics.json` at load time,
so no number on the page is typed by hand. Browsers block that request for
files opened directly from disk, so serve the repository root instead:

```bash
python -m http.server 8000
# then open http://localhost:8000/docs/
```

The page is published with GitHub Pages from the repository root
(Settings → Pages → Deploy from a branch → `main` / `(root)`). This lets the
page read `results/` directly. The empty `.nojekyll` file tells GitHub to
serve the files as they are.

## Using the final model

```python
import sys; sys.path.insert(0, "src")
from adult_ml.predict import predict, InputValidationError

record = {
    "age": 39, "workclass": "Private", "education_num": 13,
    "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Husband", "capital_gain": 0, "capital_loss": 0,
    "hours_per_week": 45, "native_country": "United-States",
}
print(predict(record))   # probability_over_50k, prediction, warnings

try:
    predict({**record, "age": "abc"})
except InputValidationError as err:
    print(err)           # "'age' must be a number, got 'abc'"
```

`predict()` re-creates the final model from the frozen settings, so steps 3
and 6–8 must have been run first. How it handles missing fields, wrong types,
out-of-range values, unseen categories and `"?"` is described in
`docs/decisions.md` (D25) and tested in `tests/test_predict.py`.

## Data

- Source: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine
  Learning Repository, dataset 2, licensed CC BY 4.0.
- Development set: `adult.data`. Held-out test set: `adult.test`, used only
  once, for the final evaluation.
- The data files are included in this repository, unchanged, in `data/raw/`
  (source: UCI Machine Learning Repository; license: CC BY 4.0).
  `adult.names` is UCI's description of the dataset.
- Step 3 does not download them again when they are present. It only checks
  their SHA-256 hashes. To download them again from UCI, delete the files or
  run `python scripts/00_download_data.py --force`.

No API keys or other secrets are needed or stored in this repository.

## How this was built

The code, analysis and write-up were produced with an AI coding assistant
(Claude Code), one phase at a time. The author reviewed the results after each
phase and made every design decision; `docs/decisions.md` records each one.
