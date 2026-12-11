# Phase 1 — EDA, cleaning, feature engineering and preprocessing

**Status:** in progress (as of 11 December 2026)
**Notebook:** `notebooks/01_phase1_eda_preprocessing.ipynb`
**Guide coverage:** steps 2–5 of `PROJECT_GUIDE.md`

---

## 1. Purpose

Phase 1 turns the two raw CSVs into leakage-free, numeric arrays that Phase 2 can load without
re-running any cleaning or fitting. Everything that learns from data — imputation values,
outlier bounds, category vocabularies, scaling statistics — is fitted on the 70% training split
only, so validation, the held-out test split and `test.csv` are transformed with the same
fitted objects instead of their own statistics.

The phase also fixes the data contract the rest of the project relies on:

- `load_raw()` is the only reader used for the raw CSVs.
- `mark_garbage_as_nan()` applies fixed rules and learns nothing, so it runs before the split
  and identically on `train.csv` and `test.csv`.
- `add_features()` is row-wise only, with every division guarded.
- The split is 70/15/15, stratified on `Target`, `RANDOM_STATE = 42`.

---

## 2. Outputs produced so far

| Output | Path | Contents | State |
|---|---|---|---|
| Null-count table | `outputs/results/first_look_nulls.csv` | 38 columns × train nulls, test nulls, null % of train | **produced** |
| Fitted preprocessor | `outputs/models/preprocessor.joblib` | fitted `ColumnTransformer` (`pre`) | pending |
| Label encoder | `outputs/models/label_encoder.joblib` | fitted `LabelEncoder` (`le`) | pending |
| Feature names | `outputs/models/feature_names.joblib` | `list[str]` from `pre.get_feature_names_out()` | pending |
| Splits | `outputs/models/splits.joblib` | `Xtr, Xva, Xte, ytr, yva, yte` (processed arrays) | pending |
| Figures | `outputs/figures/*.png` | every plot used in the report | pending |

`outputs/models/` is git-ignored (the files are large and machine-specific); share them
directly with the team. `outputs/results/` and `outputs/figures/` are tracked.

---

## 3. Results reached

All figures below come from Section 1 of the notebook, executed top to bottom in a fresh
kernel.

### 3.1 Dataset shape

| File | Rows | Columns | Feature columns | Label |
|---|---|---|---|---|
| `train.csv` | 3,539 | 38 | 36 (+ `id`) | `Target` |
| `test.csv` | 885 | 37 | 36 (+ `id`) | — |

The 36 feature columns are **identical** in both files, in the same order, so one fitted
preprocessing pipeline serves both. The raw header ships a trailing tab on
`Daytime/evening attendance\t`; `load_raw()` strips it once, which is why the clean name from
the config (`BINARY`) can be used everywhere else.

Data types: 21 integer columns, 16 float columns, 1 string column (`Target`). The floats are
grades, macro indicators, and — because pandas cannot store `NaN` in an integer column — the
code columns that carry missing values.

### 3.2 Missing values

1,453 missing cells in `train.csv` (1,223 rows, 34.6%) and 329 in `test.csv`, spread over
**the same 14 columns in both files**. No column loses more than 4.2% of its values; the
smallest column still holds 3,393 real values.

| Column | Train nulls | % of train | Test nulls |
|---|---|---:|---:|
| Admission grade | 146 | 4.13 | 26 |
| Mother's occupation | 144 | 4.07 | 35 |
| Father's occupation | 136 | 3.84 | 43 |
| Previous qualification (grade) | 121 | 3.42 | 32 |
| Curricular units 1st sem (grade) | 117 | 3.31 | 21 |
| Curricular units 2nd sem (grade) | 111 | 3.14 | 34 |
| Age at enrollment | 106 | 3.00 | 28 |
| Mother's qualification | 106 | 3.00 | 26 |
| Father's qualification | 106 | 3.00 | 24 |
| Debtor | 78 | 2.20 | 12 |
| Tuition fees up to date | 75 | 2.12 | 15 |
| Scholarship holder | 70 | 1.98 | 12 |
| Unemployment rate | 69 | 1.95 | 11 |
| Gender | 68 | 1.92 | 10 |
| **Total** | **1,453** | — | **329** |

The extra `float64` dtype on nominal columns such as `Mother's qualification`, `Gender` or
`Debtor` is an artefact of those missing values, **not** evidence that the codes are
quantities. They stay categorical/binary in preprocessing.

### 3.3 Duplicates and the identifier

- Exact duplicate rows **excluding `id`: 0** (0 including `id`).
- `id` is unique in both files and is never used as a feature.
- No rows are removed: all 3,539 labelled students enter the split. A shared feature row would
  not prove a double entry, since `id` is unique and two students can genuinely look identical
  on 36 columns. The notebook asserts the zero so a data refresh cannot silently change the
  row count.

### 3.4 Class balance and the baseline

| Class | Count | Share |
|---|---:|---:|
| Graduate | 1,767 | 49.93% |
| Dropout | 1,137 | 32.13% |
| Enrolled | 635 | 17.94% |

A model that always answers *Graduate* scores **0.4993** accuracy. That is the floor every
model must beat; the course's "starter tree" (~0.73) is the more demanding reference. `Enrolled`
is the smallest class and is expected to be the hardest one to detect.

---

## 4. Decisions taken, and the evidence behind them

| Finding | Decision | Where it is applied |
|---|---|---|
| 1,453 missing cells, 14 columns, none above 4.2% | impute; drop no column and no row | preprocessing, fitted on the training split |
| Same 14 columns missing in train and test | one fitted imputer transfers to `test.csv` | preprocessing |
| 0 duplicates ignoring `id` | keep all 3,539 rows; assert the count stays 0 | notebook Section 1 |
| `id` unique in both files | never use `id` as a feature | split and preprocessing |
| Nominal codes stored as `float64` due to nulls | treat as categorical/binary, never average them | encoding |
| Graduate = 49.93%, always-Graduate = 0.4993 | baseline to beat; report macro F1 and per-class metrics too | evaluation |
| Enrolled = 17.9%, smallest class | imbalance study on validation accuracy | Phase 2 |
| Raw header has a trailing tab | load through `load_raw()`, strip header whitespace once | config/load |

---

## 5. Hand-off contract to Phase 2

Phase 2 loads these names/artifacts and must not depend on the notebook's live state.

| Artifact | Path | Contents |
|---|---|---|
| Preprocessor | `outputs/models/preprocessor.joblib` | fitted `pre` (`ColumnTransformer`) |
| Label encoder | `outputs/models/label_encoder.joblib` | fitted `le` (`LabelEncoder`) |
| Feature names | `outputs/models/feature_names.joblib` | `list[str]` from `pre.get_feature_names_out()` |
| Splits | `outputs/models/splits.joblib` | dict with `Xtr, Xva, Xte, ytr, yva, yte` |

Variable names shared across the project: `Xtr, Xva, Xte, ytr, yva, yte, pre, le, feature_names`.

---

## 6. Still to be produced in Phase 1

| Item | Notebook section | Output it adds |
|---|---|---|
| Range-check table + `mark_garbage_as_nan(df)` | Section 2 | `outputs/results/range_checks.csv` |
| EDA figures (balance, histograms, boxplots, target rates, correlation, train vs test, missing pattern) | Section 3 | files in `outputs/figures/` |
| `add_features(df)` and encoding decisions | Section 4 | new feature columns |
| 70/15/15 stratified split | Section 5 | raw split frames |
| Preprocessor, label encoder, artifact export | Sections 6 and 8 | the four `outputs/models/*.joblib` files |
| Class-share summary for the imbalance discussion | Section 7 | counts already shown in §3.4 |

Until those land, Phase 1 has **no** cleaning, feature-engineering or preprocessing artifacts,
and `outputs/models/` stays empty.

---

## 7. Reproducing these results

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
python setup_check.py                     # environment + data sanity
jupyter lab                               # then Kernel > Restart & Run All
python scripts/check_notebooks.py         # structure, script safety, outputs policy
python scripts/check_repo.py              # no committed data/models
ruff check .
```
