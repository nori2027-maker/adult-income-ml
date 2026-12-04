# Design decisions

Every design choice in this project is recorded here with its reason.
Status: **Implemented** = in the code now; **Planned** = agreed, implemented in a later phase.

---

## Data and evaluation protocol

### D1. Data source and integrity checks — Implemented (Phase 0)
- **Decision:** Download the UCI Adult dataset (id 2, CC BY 4.0) from
  `https://archive.ics.uci.edu/static/public/2/adult.zip` with a script.
  Raw files are not committed (`data/raw/` is git-ignored). The SHA-256 of each
  extracted file is pinned in `src/adult_ml/config.py`. A mismatch stops the run.
- **Why:** Anyone can rebuild the exact same input with one command. The checksum
  makes sure every number on the web page was computed from the same bytes.
  If UCI ever changes the file, the run fails loudly instead of quietly
  producing different results.

### D2. Use the official train/test split; the test set is used once — Planned (Phase 4)
- **Decision:** `adult.data` (32,561 rows) is the development set. `adult.test`
  (16,281 rows) is the held-out test set. Models, features, hyperparameters and the
  decision threshold are all fixed before the test set is touched, and it is
  evaluated exactly once.
- **Why:** The assignment requires evaluation only on data not used in
  development. The official split is a standard benchmark, so our results
  can be compared with published work. Both splits have a similar positive rate
  (24.08% vs 23.62%), so the split is not badly skewed.

### D3. Model selection by stratified 5-fold cross-validation — Planned (Phase 2)
- **Decision:** All comparisons during development use stratified 5-fold CV on
  the development set (`random_state=42`).
- **Why:** CV gives a mean and a spread for each metric, so we can see if a
  difference between models is larger than the noise. Stratification keeps the
  ~24% positive rate in every fold.

### D4. Data cleaning rules — Implemented (Phase 0)
- **Decision:** When loading, strip the space after each comma, read `?` as
  missing, skip the non-data first line of `adult.test`, and remove the trailing
  `.` from its labels (`>50K.` → `>50K`). Hard schema problems (wrong columns,
  wrong row count, unknown labels, numbers outside a plausible range) raise
  `DataValidationError`.
- **Why:** These are known format quirks of the raw files. If they were not
  handled, the test labels would never match the training labels. Failing loudly
  on schema problems is safer than training on corrupted data.

### D5. Keep rows with missing values and duplicate rows — Implemented (Phase 0), missing-value encoding Planned (Phase 2)
- **Decision:** Rows with missing `workclass`, `occupation` or `native_country`
  (2,399 development rows, 7.4%) are kept. Missing values will be encoded as
  their own category ("Missing"). The 24 duplicate rows in the development set
  are also kept.
- **Why:** The model must also make predictions for test rows with missing
  values (1,221 rows), so dropping them would hide a real failure case.
  "Missing" can itself carry information (for example, missing `workclass` and
  `occupation` often appear together for people not in the labor force).
  The dataset has no person ID, so identical rows may be different people with
  the same attributes. Dropping them would change the data distribution.

### D17. Exploratory analysis uses the development set only — Implemented (Phase 1)
- **Decision:** `scripts/01_eda.py` loads only `adult.data`. The test set is
  never plotted or summarized before the final evaluation.
- **Why:** Anything we learn from looking at the test set (for example, which
  categories matter) could influence feature or rule choices and make the test
  score optimistic. Phase 0 only counted the test set's rows, missing values and
  class balance to check that the file is valid.

### D18. Rare categories are grouped — Planned (Phase 2)
- **Decision:** One-hot encoding will use `min_frequency` so that very rare
  categories are merged into an "infrequent" bucket, and
  `handle_unknown="infrequent_if_exist"` so that a category never seen in
  training does not crash prediction.
- **Why:** Phase 1 found tiny categories in the development set:
  `workclass` = Never-worked (7 rows) and Without-pay (14),
  `occupation` = Armed-Forces (9), `marital_status` = Married-AF-spouse (23).
  With 5-fold CV, some folds may not contain them at all, and their
  estimated effects would be pure noise. The same mechanism protects the
  prediction function against unexpected category values (Phase 5).

---

## Features

### D6. Drop `fnlwgt` — Implemented (config)
- **Decision:** `fnlwgt` is not used as a feature.
- **Why:** It is a census sampling weight (how many people in the population one
  row represents). It describes the survey design, not the person, so it should not
  help predict an individual's income. Using it could let the model learn
  sampling artifacts.

### D7. Drop `education`, keep `education_num` — Implemented (config)
- **Decision:** Only `education_num` is used.
- **Why:** `education` (text) and `education_num` (1–16) map one to one, so they
  carry the same information. `education_num` keeps the natural order of
  education levels in a single column. One-hot encoding `education` would add
  16 redundant columns.

### D8. Use `sex` and `race` only for fairness analysis — Implemented (config), analysis Planned (Phase 5)
- **Decision:** `sex` and `race` are never model inputs. They are kept in the
  data only to compare model performance across groups.
- **Why:** Predicting income from protected attributes would build historical
  pay gaps directly into the model. Keeping the columns for evaluation lets us
  measure whether the model still performs differently across groups.
- **Known limitation:** Removing these columns does **not** remove the
  information. `relationship` contains `Husband` and `Wife`, which almost
  reveal `sex`, and `native_country` is correlated with `race`. Phase 5 will
  measure the group gaps that remain instead of assuming that "not using the
  column" means "fair". D16 tests the most direct proxy, `relationship`.

### D9. Ablation without `capital_gain` and `capital_loss` — Planned (Phase 3)
- **Decision:** Train a second version of the chosen model without
  `capital_gain` and `capital_loss`, and compare it with the main model.
- **Why:** Capital gains are arguably part of income itself, so they may be
  partly "leaking" the answer. These columns are also very sparse (most values
  are 0) and top-coded (`capital_gain` = 99,999). Phase 1 confirmed this:
  87% of people have both values at 0, and all 159 people with
  `capital_gain` = 99,999 earn >50K. The ablation shows how much
  of the performance depends on them, and how well the model works for someone
  who has no investment income on record.

### D16. Fairness ablation without `relationship` (proxy for sex) — Implemented (config), comparison Planned (Phases 3 and 5)
- **Decision:** Train a third version of the chosen model without
  `relationship`, keeping `marital_status`. In Phase 5, compare it with the main
  model on (a) overall F1, precision, recall, PR-AUC and ROC-AUC, and (b) the
  gap between men and women in precision and recall.
- **Why:** Removing `sex` alone does not hide sex from the model, because other
  columns act as proxies. In `relationship`, `Husband` is almost always male
  and `Wife` is almost always female (Phase 1 shows the female share of each
  value). `marital_status` is kept because it carries the "married vs. not"
  signal without naming the spouse's role, so it is a much weaker sex proxy.
  This ablation measures the trade-off directly: how much accuracy we lose,
  and whether the gap between men and women shrinks, when the strongest proxy is
  removed.
- **Caveat:** Other weaker proxies remain (for example `occupation` and
  `hours_per_week` also differ by sex), so this ablation reduces the sex signal
  but does not remove it.

---

## Metrics

### D10. Primary metric: F1 for the `>50K` class — Planned (Phase 2)
- **Decision:** F1 for the positive class (`>50K`) is the primary metric.
  Precision and recall are always reported next to it. PR-AUC and ROC-AUC are
  secondary metrics. Accuracy is reported but not used to choose models.
- **Why:** Only ~24% of people earn more than $50K. A model that always predicts
  `<=50K` already reaches ~76% accuracy while being useless, so accuracy is
  misleading here. F1 balances precision (how many predicted `>50K` are correct)
  and recall (how many real `>50K` are found), which are the concepts covered in
  class. PR-AUC and ROC-AUC show how well the model ranks people, independent of
  any one threshold.

### D11. The decision threshold is tuned on cross-validation, not on the test set — Planned (Phase 3)
- **Decision:** F1 depends on the probability threshold. The threshold for each
  model is chosen to maximize F1 on out-of-fold CV predictions from the
  development set, then fixed before the test evaluation.
- **Why:** Choosing the threshold on the test set would leak test information
  and make the test F1 too optimistic.

---

## Methods

### D12. Two non-AI baselines — Planned (Phase 2)
- **Decision:** (a) Majority class: always predict `<=50K`. (b) A hand-written
  rule based on simple domain knowledge (for example, married and Bachelor's or
  higher, or `capital_gain > 0` → `>50K`). The exact rule is written before
  looking at model results.
- **Why:** The majority baseline shows why accuracy is misleading (its F1 is 0).
  The rule baseline is the bar that ML must clear to be worth its added
  complexity.

### D13. Two ML models — Planned (Phase 3)
- **Decision:** Logistic regression (one-hot + scaling) and
  HistGradientBoostingClassifier.
- **Why:** Logistic regression is simple and easy to explain through its
  coefficients. Gradient-boosted trees capture nonlinear effects and
  interactions (for example, age × hours) and are usually strong on tabular data.
  The two models sit at different points on the accuracy vs.
  interpretability trade-off.

---

## Reproducibility and environment

### D14. Fixed seeds and pinned versions — Implemented (Phase 0)
- **Decision:** `random_state=42` everywhere (`config.RANDOM_STATE`). Package versions are pinned
  in `requirements.txt`. All numbers go to `results/metrics.json` and all
  figures go to `results/figures/`, written only by scripts.
- **Why:** Every number and figure on the web page can be regenerated exactly by
  running the scripts. No numbers are copied in by hand.

### D15. Virtual environment outside the repository — Implemented (Phase 0)
- **Decision:** The author's virtual environment lives at a short path outside
  the repository. The README tells users to create one wherever they like.
- **Why:** On Windows, the deep local path of this project exceeded the
  260-character path limit when installing scikit-learn's dependency
  (`joblib` test files). Keeping the environment out of the repo also keeps it
  out of version control and cloud sync.
