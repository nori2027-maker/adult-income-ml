# Design decisions

Every design choice in this project is recorded here with its reason.
Status: **Implemented** = in the code now; **Planned** = agreed, implemented in a later phase.

---

## Data and evaluation protocol

### D0. Dataset choice: UCI Adult — Decided (before Phase 0)
- **Decision:** Use UCI Adult (Census Income) to predict whether income exceeds $50K.
- **Candidates considered:** Default of Credit Card Clients, Bank Marketing,
  SMS Spam Collection, College Scorecard, and UCI Adult.
- **Criteria:**
  - It can be downloaded without registration.
  - It is a clean table with an unambiguous label.
  - It connects to the course material: the data is imbalanced, so precision,
    recall and F1 matter.
- **Why Adult:** It links directly to the original interest in education and
  income, its columns are easy to understand, and it comes with an official
  train/test split. Default of Credit Card Clients was the runner-up, but its
  columns are coded and some category values are undocumented.
- **Framing:** The original interest ("MBA and salary") is a causal question
  that observational data cannot answer. The project therefore asks a predictive
  question: given education and other attributes, who is a high earner?

### D1. Data source and integrity checks — Implemented (Phase 0)
- **Decision:** Download the UCI Adult dataset (id 2, CC BY 4.0) from
  `https://archive.ics.uci.edu/static/public/2/adult.zip` with a script.
  The raw files are committed in `data/raw/`, unchanged, because the assignment
  asks for the evaluation data to be included in the submission (CC BY 4.0
  allows this with attribution). `.gitattributes` turns off line-ending
  conversion for them, so the bytes stay the same after any clone. If the
  files are present, the script skips the download and only checks them;
  `--force` downloads them again. The SHA-256 of each
  extracted file is pinned in `src/adult_ml/config.py`. A mismatch stops the run.
- **Why:** Anyone can rebuild the exact same input with one command. The checksum
  makes sure every number on the web page was computed from the same bytes.
  If UCI ever changes the file, the run fails loudly instead of quietly
  producing different results.

### D2. Use the official train/test split; the test set is used once — Implemented (Phase 4, see D23)
- **Decision:** `adult.data` (32,561 rows) is the development set. `adult.test`
  (16,281 rows) is the held-out test set. Models, features, hyperparameters and the
  decision threshold are all fixed before the test set is touched, and it is
  evaluated exactly once.
- **Why:** The assignment requires evaluation only on data not used in
  development. The official split is a standard benchmark, so our results
  can be compared with published work. Both splits have a similar positive rate
  (24.08% vs 23.62%), so the split is not badly skewed.

### D3. Model selection by stratified 5-fold cross-validation — Implemented (Phase 2)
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

### D5. Keep rows with missing values and duplicate rows — Implemented (Phases 0 and 2)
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

### D18. Rare categories are grouped — Implemented (Phase 2)
- **Decision:** One-hot encoding uses `min_frequency=30` (about 0.1% of the
  development set) so that very rare
  categories are merged into an "infrequent" bucket, and
  `handle_unknown="infrequent_if_exist"` so that a category never seen in
  training does not crash prediction.
- **Why:** Phase 1 found tiny categories in the development set:
  `workclass` = Never-worked (7 rows) and Without-pay (14),
  `occupation` = Armed-Forces (9), `marital_status` = Married-AF-spouse (23).
  With 5-fold CV, some folds may not contain them at all, and their
  estimated effects would be pure noise. The same mechanism protects the
  prediction function against unexpected category values (Phase 5).
- **Result:** The categories above, plus 15 rare values of `native_country`,
  are merged (list in `phase2_baselines.preprocessing` in `metrics.json`).
  Numeric columns also get median imputation, so a missing number at
  prediction time does not crash the pipeline.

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

### D8. Use `sex` and `race` only for fairness analysis — Implemented (config; analysis in D22, D23, D24)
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

### D9. Ablation without `capital_gain` and `capital_loss` — Implemented (Phase 3)
- **Decision:** Train a second version of the chosen model without
  `capital_gain` and `capital_loss`, and compare it with the main model.
- **Why:** Capital gains are arguably part of income itself, so they may be
  partly "leaking" the answer. These columns are also very sparse (most values
  are 0) and top-coded (`capital_gain` = 99,999). Phase 1 confirmed this:
  87% of people have both values at 0, and all 159 people with
  `capital_gain` = 99,999 earn >50K. The ablation shows how much
  of the performance depends on them, and how well the model works for someone
  who has no investment income on record.

### D16. Fairness ablation without `relationship` (proxy for sex) — Implemented (Phases 3, 3b and 4; results in D22 and D23)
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

### D11. The decision threshold is tuned on cross-validation, not on the test set — Implemented (Phase 3)
- **Decision:** F1 depends on the probability threshold. The threshold for each
  model is chosen to maximize F1 on out-of-fold CV predictions from the
  development set, then fixed before the test evaluation.
- **Why:** Choosing the threshold on the test set would leak test information
  and make the test F1 too optimistic.

---

## Methods

### D12. Three non-AI baselines — Implemented (Phase 2)
- **Decision:** All three are fixed rules with no learned parameters:
  - **(a) Majority class:** predict `<=50K` for everyone.
  - **(b) Simple rule:** `education_num >= 13` (Bachelors or higher) → `>50K`.
  - **(c) Considered rule:** (married **and** `education_num >= 13`) **or**
    `capital_gain > 0` → `>50K`. "Married" means `marital_status` is
    `Married-civ-spouse` or `Married-AF-spouse` (living with a spouse);
    `Married-spouse-absent` is not counted.
- **Why:**
  - (a) shows why accuracy alone is misleading: it gets ~76% accuracy but finds
    no high earners (recall 0, F1 0).
  - (b) is the simplest sensible one-variable rule. In the Phase 1 EDA the share
    of >50K jumps at `education_num = 13` (19–26% below, 41% at Bachelors and
    55–74% above).
  - (c) combines the three strongest signals in the EDA: being married and
    living with a spouse (45% >50K vs. 5–10% otherwise), a degree, and any
    capital gain (62% >50K). It is the kind of rule a domain expert could
    write by hand, so ML has to beat it to be worth its complexity.
  - The rules were written before any model was trained and are never changed
    based on model or test results.
- **Caveat:** The cut-off 13 in (b) and (c) was chosen by looking at the whole
  development set, including the rows that later serve as CV validation folds.
  This makes the baselines' CV scores slightly optimistic. Because that only
  makes the baselines harder to beat, it does not favor the ML models.
- **Evaluation:** The baselines are scored on the same 5 CV validation folds as
  the models (D3). Their scores are hard 0/1 predictions, so their PR-AUC and
  ROC-AUC describe a single operating point, not a ranking.

### D13. Two ML models — Implemented (Phase 3)
- **Decision:** Logistic regression (one-hot + scaling) and
  HistGradientBoostingClassifier (HGB). Each is one scikit-learn `Pipeline`
  (preprocessing + classifier), so preprocessing is re-fit inside every CV
  training fold and never sees the validation fold.
- **Why:** Logistic regression is simple and easy to explain through its
  coefficients. Gradient-boosted trees capture nonlinear effects and
  interactions (for example, age × hours) and are usually strong on tabular data.
  The two models sit at different points on the accuracy vs.
  interpretability trade-off.
- **Alternatives not tried:** random forests and neural networks were ruled
  out before any training, on general grounds rather than measured results.
  A random forest is another tree ensemble and rarely beats gradient boosting
  on tabular data like this. A neural network needs much more tuning and is
  harder to explain, for little expected gain on 32,561 rows of mostly
  categorical data. Logistic regression and HGB already cover both ends of the
  accuracy vs. interpretability trade-off. (Added after Phase 6 at the
  author's request. Nothing else changed.)
- **Details:** HGB uses the same one-hot preprocessing as logistic regression
  (without scaling) so missing and unseen categories are handled the same way
  in both models (D5, D18). HGB's `early_stopping` is turned off so that the
  number of trees is fixed by the grid and results are fully deterministic.
- **Final model: HGB.** Logistic regression stays in the project as a
  comparison model and is also evaluated on the test set in Phase 4.
  The choice was made from the Phase 3 CV results only, before the test set was
  used.
  - **Accuracy:** with the main features, HGB's CV F1 is 0.733 vs. 0.691 for
    logistic regression, a difference of about 0.04. The fold-to-fold standard
    deviation of F1 is only 0.002–0.003 for each model, so the gap is more than
    ten times larger than the noise and is not a lucky split. HGB is also
    better on every secondary metric (PR-AUC 0.831 vs. 0.765).
  - **Interpretability:** HGB cannot be read off from coefficients like
    logistic regression. We make up for this with permutation importance (which
    inputs the model relies on) and by keeping logistic regression as a
    transparent comparison: both models rank the same top inputs
    (`capital_gain`, `marital_status`, `education_num`).
  - **Speed:** HGB trains in about 1 s vs. 0.2 s per fold. Both are fast
    enough for this data size, so speed does not decide the choice.
- **Feature set (main vs. no_relationship):** decided separately, see D22.

### D22. Choose the final feature set from CV results by sex, before the test set — Decided (Phase 3b): HGB main
- **Decision:** Choose between HGB `main` and HGB `no_relationship` using
  out-of-fold CV predictions on the development set, grouped by sex
  (`scripts/03b_cv_fairness.py`). The test set is not used for this choice.
- **Why:** If we compared the two on the test set and then picked the one that
  looked fairer, the test results would no longer be an unbiased estimate (D2).
- **Evidence (CV, out-of-fold):**

  | Feature set | Group | Precision | Recall | F1 | Predicted >50K | Actual >50K |
  |---|---|---|---|---|---|---|
  | main (thr 0.374) | Male | 0.702 | 0.780 | 0.739 | 0.339 | 0.306 |
  | main (thr 0.374) | Female | 0.694 | 0.704 | 0.699 | 0.111 | 0.110 |
  | no_relationship (thr 0.395) | Male | 0.711 | 0.766 | 0.738 | 0.330 | 0.306 |
  | no_relationship (thr 0.395) | Female | 0.741 | 0.621 | 0.676 | 0.092 | 0.110 |

  - Removing `relationship` **widens** the male–female recall gap
    (+0.076 → +0.145) and the F1 gap (+0.040 → +0.062). It does not narrow them.
  - The threshold is not the cause: scoring both models at the same threshold
    gives nearly the same gaps (`by_sex_at_each_threshold` in `metrics.json`).
  - The loss is concentrated among wives: recall for women with
    `relationship = Wife` falls from 0.831 to 0.704, while other women barely
    change (0.487 → 0.478). Without `relationship`, a married woman shares the
    `Married-civ-spouse` category with husbands (89% of that category is male),
    and the model can no longer use the fact that wives in this data have
    a >50K rate (48%) similar to husbands (45%).
  - Lesson: removing a proxy for a protected attribute does not automatically
    make a model fairer. Here the proxy was helping the model recognize
    high-earning women.
- **Choice: HGB with the `main` feature set** (decided before the test set was
  used).
  - **Fairer in outcomes:** overall F1 is slightly higher (0.733 vs. 0.729), the
    male–female recall gap is about half as large (+0.076 vs. +0.145), and the
    share of women predicted >50K (11.1%) is almost the same as the share of
    women who actually earn >50K (11.0%). With `no_relationship` that share drops
    to 9.2%.
  - **Why removing the proxy hurts women:** without `relationship`, married
    women fall into the `Married-civ-spouse` group, which is 89% male. The model
    can no longer recognize that wives in this data earn >50K about as often as
    husbands, so it misses more high-earning women.
  - **Limitation:** `main` uses `relationship` as an input, and this column
    almost reveals sex (`Husband` / `Wife`). In regulated uses such as lending,
    hiring or housing, using information this close to a protected attribute
    may itself be a problem, regardless of the outcome metrics. Whether
    "fairer outcomes" or "no proxy inputs" matters more depends on the use case
    and its legal context, so this choice should be revisited before any
    real-world use.

  Status: **Decided — HGB main.**

### D23. Test-set evaluation protocol — Implemented (Phase 4)
- **Decision:**
  - The final model (HGB, main), its hyperparameters and its threshold were
    fixed and committed to git (commit `83e5e2e`) before the test set was
    used.
  - `scripts/04_test_eval.py` contains no tuning code. It reads the frozen
    hyperparameters and thresholds from `phase3_models`, re-fits each model
    once on the full development set (32,561 rows), and scores it once on
    `adult.test` (16,281 rows). The settings and their SHA-256 hash are saved
    in `phase4_test.frozen_settings`.
  - For comparison, the same test set also scores the three baselines,
    logistic regression (main), HGB no_capital and HGB no_relationship.
    They were not used to change the final model.
  - Uncertainty: 95% percentile bootstrap intervals for F1 (1,000 resamples,
    `random_state=42`, the same resamples for every method).
- **Why:**
  - Re-fitting on the full development set uses all available training data.
    The thresholds were chosen for models trained on 80% of it, but the
    test-vs-CV comparison below shows that they still transfer well.
  - Freezing and hashing the settings makes it possible to check that nothing
    was adjusted after seeing test results.
  - Re-running the script reproduces the same numbers. "Used once" means that
    no decision was made after looking at the test results.
- **Result:** the final model reaches test F1 **0.7235** (95% CI 0.712–0.735),
  precision 0.691, recall 0.759, PR-AUC 0.828, ROC-AUC 0.928. This is 0.010
  below its CV F1 (0.733), which fits the small optimism described in D20.
  It is clearly above baseline (c) (0.583, CI 0.570–0.597) and logistic
  regression (0.685, CI 0.674–0.697); none of the intervals overlap. The
  male–female recall gap on the test set is +0.070 (CV: +0.076).
  HGB no_relationship has the same overall F1 (0.723) but a larger recall gap
  (+0.124), which confirms the D22 finding on unseen data.

### D24. How we look for failures by subgroup — Implemented (Phase 5)
- **Decision:** On the test set, with the final model and threshold unchanged,
  report precision, recall and F1 by age group, education, occupation, weekly
  hours and race (`scripts/05_failure_analysis.py`). Each group also gets its
  size, its number of actual >50K, its base rate, and a 95% bootstrap interval
  for F1 (500 resamples). Groups with fewer than 30 actual >50K are flagged
  "too few to judge" and excluded from the "weakest groups" list.
- **Why:** A single overall F1 hides where the model breaks. Small groups give
  very noisy F1 (for example, Armed-Forces has 4 positives and an F1 interval
  of 0–1), so ranking them would only highlight noise. Grouping is done on the
  original columns, so any reader can repeat the analysis.
- **Consistency check:** the script re-creates the final model through the
  safe `predict()` path and stops if its test F1 does not match Phase 4. This
  guarantees that the analysis describes the same predictions.
- **Findings (test set; overall F1 0.7235, P 0.691, R 0.759):**
  - The weakest groups are those where >50K is rare, and the model fails there
    mainly by **missing high earners (low recall)**, not by false alarms:

    | Group | n | Actual >50K | Base rate | Precision | Recall | F1 |
    |---|---|---|---|---|---|---|
    | Occupation: Handlers-cleaners | 702 | 52 | 7.4% | 0.542 | 0.250 | 0.342 |
    | Education: 1–8 (no HS diploma) | 2,155 | 122 | 5.7% | 0.756 | 0.254 | 0.380 |
    | Occupation: Farming-fishing | 496 | 58 | 11.7% | 0.645 | 0.345 | 0.449 |
    | Occupation: Other-service | 1,628 | 67 | 4.1% | 0.852 | 0.343 | 0.489 |
    | Occupation: Missing | 966 | 74 | 7.7% | 0.529 | 0.486 | 0.507 |
    | Occupation: Transport-moving | 758 | 161 | 21.2% | 0.512 | 0.509 | 0.511 |
    | Occupation: Machine-op-inspct | 1,020 | 122 | 12.0% | 0.647 | 0.451 | 0.531 |
    | Education: 9 (HS-grad) | 5,283 | 828 | 15.7% | 0.597 | 0.523 | 0.558 |

  - Age: the youngest (17–24: recall 0.41, only 32 positives) and the oldest
    (65+: recall 0.58) are missed most often. Ages 35–64 are above average.
  - Hours: people working under 35 hours/week have lower F1 (0.62–0.64)
    than those working 41+ hours (0.73–0.78).
  - Education: performance rises steadily with education, from F1 0.38 (no
    HS diploma) to 0.90 (Prof-school/Doctorate).
  - Race: F1 ranges from 0.68 (Black, Amer-Indian-Eskimo) to 0.73 (White).
    The intervals overlap, and Amer-Indian-Eskimo (19 positives) and Other
    (25 positives) are too small to judge.
- **Interpretation:** The model learned the typical profile of a high earner
  (married, degree, managerial or professional job, 40+ hours, middle age).
  People who earn >50K *without* that profile are the ones it misses. This is
  the main failure mode to explain to users: a "<=50K" prediction is least
  reliable for people in low-income occupations and education levels.

### D25. Unexpected input to predict(): fail loudly on unusable values, handle known gaps safely — Implemented (Phase 5)
- **Decision:** `src/adult_ml/predict.py` validates every request before the
  model sees it:

  | Input problem | Handling |
  |---|---|
  | Required field absent | `InputValidationError` naming the field (and row) |
  | Numeric field not a number (`age="abc"`, `True`, a list) | `InputValidationError` |
  | Numeric field missing, `"?"`, empty, NaN or infinite | `InputValidationError` |
  | Numeric field outside the allowed range (`age=-5`, `hours_per_week=200`) | `InputValidationError` showing the allowed range |
  | Numeric field allowed but outside the training range (e.g. `age=110`) | prediction + warning ("extrapolation") |
  | Categorical field `"?"`, empty, `None` or NaN | treated as `Missing`, as in training + warning |
  | Category never seen in training (`workclass="Space-agency"`) | treated as an infrequent category + warning |
  | Categorical field not text (`workclass=5`) | `InputValidationError` |
  | Extra fields (`sex`, `race`, `fnlwgt`) | ignored + warning; they cannot change the prediction |
  | Empty input or wrong container type | `InputValidationError` |

  All problems in one request are collected and reported together. Text
  numbers (`"39"`) and extra spaces (`" Private "`) are accepted, because they
  are unambiguous.
- **Why:**
  - **Numbers fail loudly, categories degrade safely.** A wrong or missing
    number (for example a negative age) usually means a bug or a data-entry
    error. Imputing it silently would give a confident-looking prediction built
    on made-up data.
  - A missing or new category is a normal situation that training already
    covered. 7% of the training rows had missing categories (D5), and rare
    categories were merged into an infrequent bucket (D18). So the model has a
    sensible way to handle them, and a warning tells the caller.
  - The allowed ranges come from `config.NUMERIC_RANGES` (for example
    `hours_per_week` 1–99, which is also the census coding limit).
  - Warnings for extrapolation make clear when a prediction rests on
    inputs unlike anything in training.
- **Tests:** `tests/test_predict.py` (38 cases) covers each row of the table,
  plus a test that re-creates the real final model and reproduces the Phase 4
  test F1 exactly. All 53 tests in the project pass.

### D26. A sample of confident errors is saved for manual reading — Implemented (Phase 5)
- **Decision:** `results/errors_sample.csv` stores the 10 test rows with the
  highest predicted probability among false positives (predicted >50K,
  actually <=50K) and the 10 with the lowest probability among false
  negatives (predicted <=50K, actually >50K). It includes every original
  column (including `sex`, `race` and `fnlwgt`, which the model does not use),
  the predicted probability, and the row's position in `adult.test`.
- **Why:** Aggregate tables show *where* the model fails. Reading individual
  confident mistakes helps explain *why*, and can reveal label noise. The
  project owner reads these rows and draws the conclusions; the script does not
  interpret them. The 20 rows come from a public CC BY 4.0 dataset with no
  names or IDs, so they are safe to publish.

### D27. The web page reads every number from results/metrics.json — Implemented (Phase 6)
- **Decision:** `docs/index.html` contains no result numbers typed by hand.
  At load time it fetches `results/metrics.json`. Every number in the text and
  tables is filled in from that file, or computed from it with simple
  arithmetic in the page (for example, a difference between two stored
  values). Figures are the PNGs in `results/figures/`. Metric values are shown
  exactly as stored (4 decimals) to avoid rounding a number twice (see the
  rounding fix in Phase 5). The counts in the "20 most confident mistakes"
  paragraph are computed by `scripts/05_failure_analysis.py` from
  `results/errors_sample.csv` and stored in `phase5_failure.error_traits`.
- **Why:** If a script changes, the page cannot show stale or mistyped
  numbers, and anyone who re-runs the pipeline gets a page that matches their
  own `metrics.json`. A hand count in an earlier draft of the error summary
  was off by one in two places, which shows why this matters.
- **Publishing:** GitHub Pages serves the repository root, not only `docs/`,
  so the page can read `../results/` without copying files. `index.html` at
  the root redirects to `docs/`, and `.nojekyll` makes GitHub serve files
  unchanged.
- **If the data cannot load** (for example, the file was opened from disk),
  the page shows a visible error message instead of blank or invalid numbers.

### D19. Hyperparameters are tuned by CV PR-AUC — Implemented (Phase 3)
- **Decision:** `GridSearchCV` with the same 5 folds, scoring
  `average_precision` (PR-AUC). Grids: logistic regression
  `C ∈ {0.01, 0.1, 1, 10}`; HGB `learning_rate ∈ {0.05, 0.1}`,
  `max_leaf_nodes ∈ {15, 31}`, `max_iter ∈ {200, 400}`. Each model is tuned
  separately on each feature set (main, no_capital, no_relationship).
- **Why:** F1 depends on the threshold, which is tuned in a separate step
  (D11). Tuning hyperparameters by F1 at a fixed 0.5 threshold would mix the
  two choices and favor models that happen to be calibrated near 0.5. PR-AUC
  measures ranking quality for the positive class across all thresholds, so it
  is the right target for the hyperparameters. The threshold step then
  converts the best ranking into the best F1. Re-tuning on each feature set
  makes the ablations fair, because a model that lost features may need
  different settings.
- **Result:** The HGB grid is flat (PR-AUC 0.825–0.831, about one standard
  deviation apart), so the best value sitting on the edge of the grid
  (`max_iter = 400`) is not a sign that a much better setting was missed.

### D20. CV scores in Phase 3 are slightly optimistic; the test set is the honest estimate — Implemented (Phase 3)
- **Decision:** Phase 3 reports CV metrics at the tuned threshold. Both the
  hyperparameters and the threshold were chosen on the same out-of-fold
  predictions that are being reported.
- **Why it is acceptable:** These numbers are used only to *compare* options
  on the development set. Every option gets the same advantage, so the
  comparison stays fair. The unbiased estimate of real-world performance is the
  single test-set evaluation in Phase 4 (D2). Phase 3 also reports F1 at the
  default 0.5 threshold, which involves no threshold tuning.

### D21. Training time is reported as approximate — Implemented (Phase 3)
- **Decision:** Mean wall-clock fit and predict time per CV fold (about 26,000
  training rows) is recorded in `metrics.json` together with the machine's
  platform and CPU count.
- **Why:** Speed is one of the trade-offs between the two models, but time
  depends on hardware and background load, so it will not reproduce exactly
  (all other numbers do). It should be read as an order of magnitude
  (≈0.2 s vs. ≈1 s), not as a precise value.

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
