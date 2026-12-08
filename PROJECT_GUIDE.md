# Student Dropout & Academic Success Prediction: Project Guide

AI course team project + Kaggle competition. Predict `Target` (Graduate / Dropout / Enrolled) for 885 students.

**Deadline (project + Kaggle): 20 Dec 2026, 11:30 PM.** Phase 1 (EDA + preprocessing) is discussed in the final lecture week, so it must be ready first.

**Working style: notebook-first (the professor prefers notebooks).** You do all the work in two Jupyter notebooks (one per phase) and export a single `pipeline.py` at the end, because the brief still requires a Python file.

---

## 0. Rules to remember

- Don't share code outside the team (plagiarism = 0 for the whole project). **Keep the GitHub repo private.**
- Don't use external data, including the original UCI/Kaggle versions of this dataset.
- Anything learned from the training data (imputation values, outlier bounds, encoders, scalers) must be applied the same way to validation, test and `test.csv`.
- Required models: **KNN, Decision Tree, MLP**. Required feature selection: **Genetic Algorithm**. Required tuning: **grid or random search**. Required metric: **accuracy**.
- Split `train.csv` into **70% train / 15% validation / 15% test**. GA fitness = accuracy on the validation data.
- Kaggle: submit **as a team only**, max **4 submissions/day shared by all members**, labels must be the strings `Graduate`/`Dropout`/`Enrolled`.
- Deliverables: the **notebooks** (main work, used in the discussions), **one Python file** (`pipeline.py`, exported from the notebooks) that runs the whole pipeline end to end, plus the report (Moodle), plus Kaggle participation.

---

## 1. Folder structure and notebook workflow

```
student-dropout-ai/
├── README.md
├── PROJECT_GUIDE.md            # this file
├── requirements.txt
├── .gitignore
├── pipeline.py                 # exported from the notebooks, runs end to end (final deliverable)
│
├── data/
│   └── raw/                    # train.csv, test.csv, sample_submission.csv (never edit these)
│
├── notebooks/
│   ├── 01_phase1_eda_preprocessing.ipynb   # Phase 1: EDA, sanity checks, cleaning, features, split, preprocessing
│   └── 02_phase2_ga_models_kaggle.ipynb    # Phase 2: GA, models, tuning, evaluation, Kaggle submission
│
├── outputs/
│   ├── figures/                # every plot used in the report
│   ├── models/                 # saved .joblib files (preprocessor, GA mask, models)
│   ├── results/                # CSV/JSON tables: range checks, tuning results, metrics
│   └── submissions/            # submission_YYYYMMDD_vN.csv + submission_log.md
│
└── report/
    ├── report.docx (or .tex)
    └── figures/                # copies of figures used in the report
```

Helper functions (cleaning, feature engineering, GA, evaluation) live as cells inside the notebooks. There is no `src/` folder.

`.gitignore` (minimum):

```
.venv/
__pycache__/
.ipynb_checkpoints/
data/raw/
outputs/models/
*.joblib
.DS_Store
```

> Raw data is git-ignored so it never leaks if the repo is ever made public. Share the CSVs with teammates directly.

### Notebook rules

- Structure every section as: a markdown heading, a short "decision and why" cell, then the code. The notebook doubles as your report outline.
- First cell of each notebook: imports, `RANDOM_STATE = 42`, config (see Step 1). Keep the notebook order: Phase 1 steps 2-5 in notebook 01, steps 6-9 in notebook 02.
- Show the key outputs in the notebook (range-check table, class balance, GA convergence plot, confusion matrices) so you can scroll straight to them in the discussion.
- Before every discussion and before every commit: **Kernel > Restart and Run All**. This catches hidden state, the most common notebook bug.
- Write code that will also run as a script: no `%magic` lines, no `!pip install`, use `print()` instead of bare `display()`, and save figures with `plt.savefig(...)` as well as showing them.
- Notebook 02 must not depend on variables only defined in notebook 01. Either re-run the Phase 1 cells at its top, or load what Phase 1 saved from `outputs/models/` (preprocessor, splits).

---

## 2. Setup

### 2.1 Environment

Windows (PowerShell):

```powershell
mkdir student-dropout-ai; cd student-dropout-ai
git init
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

`requirements.txt`:

```
numpy
pandas
scikit-learn>=1.2
matplotlib
seaborn
imbalanced-learn
deap
joblib
jupyter
```

```bash
pip install -r requirements.txt
```

### 2.2 Git workflow for a team

1. One person creates a **private** repo and invites everyone.
2. Each person works on a branch: `git checkout -b eda-ali`, then opens a pull request into `main`.
3. Commit small and often. Never commit directly to `main` in the last days.
4. Notebooks create merge conflicts, so only one person edits a given notebook at a time. Work in separate copies for experiments and paste the final cells into the main notebook.

### 2.3 Kaggle

1. Join the competition, then go to the **Team** tab and create/join the team with the **official team name**. Do this before any submission.
2. Remember: 4 submissions/day for the whole team. Agree who submits and log every submission (see section 9).

### 2.4 Team split

The split between the 5 devs is in **`TEAM_SPLIT.md`**: one split for Phase 1 (EDA and preprocessing) and one for Phase 2 (GA, modeling, Kaggle), with the tasks of each dev. The professor wants the whole team in modeling, so every dev owns a model or modeling study in Phase 2.

Agree early on what notebook 01 produces (`Xtr, Xva, Xte, ytr, yva, yte`, the fitted preprocessor `pre`, `feature_names`, the label encoder `le`) so the GA and model people can start from those variables without waiting. The exact hand-offs are in the Phase 1 contract table in `TEAM_SPLIT.md`.
---

## 3. Timeline (today is 8 Dec; deadline 20 Dec)

| Dates | Goal |
|---|---|
| 8-9 Dec | Setup, Kaggle team, data in place, EDA started |
| 10-11 Dec | Finish EDA + range-check table + cleaning rules (**Phase 1 material**) |
| 12-13 Dec | Feature engineering, preprocessing pipeline, 70/15/15 split. Phase 1 ready |
| 14-15 Dec | GA feature selection, baseline models |
| 16-17 Dec | Hyper-parameter tuning, evaluation, first Kaggle submissions |
| 18-19 Dec | Export `pipeline.py` from the notebooks and run it on a clean environment, report, discussion rehearsal |
| 20 Dec | Buffer only. Submit on Moodle and Kaggle early, not at 11:29 PM |

Phase 1 is discussed in the final lecture week, so check the schedule your instructor sends and pull the Phase 1 date earlier if needed.

---

## 4. Step 1: Config (first cell of each notebook)

```python
import os
from pathlib import Path

RANDOM_STATE = 42

# Works from notebooks/ (Jupyter) and from the project root (pipeline.py)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)   # so relative paths like "data/raw/train.csv" work in both places

TARGET = "Target"
ID_COL = "id"

# Verify these names against df.columns: spelling must match the CSV exactly.
CATEGORICAL_CODES = [
    "Marital status", "Nacionality", "Mother's qualification",
    "Father's qualification", "Mother's occupation", "Father's occupation",
    "Application mode", "Course", "Previous qualification",
]
BINARY = [
    "Gender", "International", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Scholarship holder",
    "Daytime/evening attendance",
]
# Everything else (grades, counts, age, macro indicators, Application order) is numeric.
```

Run `print(list(train.columns))` once and copy the exact names. Typos here silently break everything later.

---

## 5. Step 2: EDA and sanity checks (Phase 1)

Do this on `train.csv` first, then compare with `test.csv`. Save every plot to `outputs/figures/`.

### 5.1 First look

```python
import pandas as pd
train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")

print(train.shape, test.shape)
train.info()
print(train.isna().sum().sort_values(ascending=False).head(15))
print("duplicates (ignoring id):", train.drop(columns="id").duplicated().sum())
print(train["Target"].value_counts(normalize=True))
```

### 5.2 Range-check table (the most important Phase 1 artifact)

Build a table: **column, expected range, violations found, action taken**. Examples of checks (confirm the scales by looking at the actual distributions; these are the usual scales for this kind of Portuguese data):

| Check | Expected | Typical action |
|---|---|---|
| Binary columns | only 0 or 1 | other values -> NaN |
| `Marital status` | 1 to 6 | out of range -> NaN |
| Grades (`Previous qualification (grade)`, `Admission grade`) | 0 to 200 | out of range -> NaN |
| Semester grade averages | 0 to 20 | out of range -> NaN. **0 is a genuine value**, so don't remove it |
| Curricular unit counts | integers >= 0 | negative -> NaN |
| `approved` vs `enrolled` | approved should not exceed what was enrolled/credited (check the logic per semester) | flag and decide |
| `Age at enrollment` | plausible adult/student age | extreme -> investigate before capping |
| Macro columns | only ~10 distinct values (period indicator) | confirm, treat as numeric or as period category |

Implement the rule-based part as a function in the Phase 1 notebook:

```python
import numpy as np

def mark_garbage_as_nan(df):
    df = df.copy()
    for c in ["Gender", "International", "Displaced", "Educational special needs",
              "Debtor", "Tuition fees up to date", "Scholarship holder",
              "Daytime/evening attendance"]:
        df.loc[~df[c].isin([0, 1]), c] = np.nan
    # add the rest of your range rules here (grades, counts, marital status...)
    return df
```

This function applies fixed rules and learns nothing from the data, so it is safe to run **before** the split. Run it identically on train and test.

### 5.3 What to plot and discuss

- Class balance bar chart (and note that accuracy of "always Graduate" is about 50%)
- Histograms and boxplots for numeric columns (outliers)
- Target rate by `Course`, `Scholarship holder`, `Tuition fees up to date`, `Debtor`
- Correlation heatmap of numeric features with an encoded target
- Train vs test distribution comparison (are they similar?)
- Missing-value pattern (are values missing at random?)

Write down every finding and the decision it caused. The report and the discussion are built from this list.

---

## 6. Step 3: Feature engineering

Row-wise formulas with no fitting are safe before the split. Guard every division.

```python
import numpy as np

def add_features(df):
    df = df.copy()
    for s in ["1st", "2nd"]:
        enr = df[f"Curricular units {s} sem (enrolled)"]
        app = df[f"Curricular units {s} sem (approved)"]
        ev = df[f"Curricular units {s} sem (evaluations)"]
        df[f"approval_rate_{s}"] = np.where(enr > 0, app / enr, 0)
        df[f"evals_per_unit_{s}"] = np.where(enr > 0, ev / enr, 0)
    df["approved_total"] = (df["Curricular units 1st sem (approved)"]
                            + df["Curricular units 2nd sem (approved)"])
    df["grade_change"] = (df["Curricular units 2nd sem (grade)"]
                          - df["Curricular units 1st sem (grade)"])
    df["approved_change"] = (df["Curricular units 2nd sem (approved)"]
                             - df["Curricular units 1st sem (approved)"])
    return df
```

More ideas: parent qualification/occupation grouped into a few levels, age bands, `credited + enrolled` totals. Test each idea: keep it only if you can explain why it should matter.

---

## 7. Step 4: Split (before any fitting)

```python
from sklearn.model_selection import train_test_split

X = train.drop(columns=["id", "Target"])
y = train["Target"]

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE)
```

Result: 70% / 15% / 15%, class proportions preserved. **The 15% test split is touched exactly once at the end.**

---

## 8. Step 5: Preprocessing pipeline

Everything here is **fitted on X_train only**, then applied to val, test and `test.csv`.

```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

class Winsorizer(BaseEstimator, TransformerMixin):
    """Learn IQR bounds on train; clip everywhere."""
    def __init__(self, k=1.5):
        self.k = k
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lo_, self.hi_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

def build_preprocessor(numeric_cols):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("cap", Winsorizer(k=1.5)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                                 sparse_output=False)),
    ])
    binary = SimpleImputer(strategy="most_frequent")
    return ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("cat", categorical, CATEGORICAL_CODES),
        ("bin", binary, BINARY),
    ])
```

Usage:

```python
numeric_cols = [c for c in X_train.columns if c not in CATEGORICAL_CODES + BINARY]
pre = build_preprocessor(numeric_cols)
Xtr = pre.fit_transform(X_train)          # fit ONLY here
Xva, Xte = pre.transform(X_val), pre.transform(X_test)
feature_names = pre.get_feature_names_out()

le = LabelEncoder().fit(y_train)           # Target -> 0/1/2
ytr, yva, yte = le.transform(y_train), le.transform(y_val), le.transform(y_test)
```

Design notes you must be able to defend:

- **Median** imputation is robust to outliers. **Mode** is for categorical codes.
- `min_frequency=0.01` groups rare categories (rare `Course`/occupation codes) into one "infrequent" column, keeping the feature count manageable for the GA and KNN.
- Scaling matters for KNN and MLP (distance and gradient based). Trees don't need it but it doesn't hurt.
- Winsorizing (capping) keeps all rows. Say why you capped instead of dropping.
- Duplicates: check them. Since `id` is random and unique, check duplicates **excluding id**. Remove only if they are exact duplicates and justify it.

### Class imbalance (Enrolled is about 18%)

Try, and compare on validation accuracy:

1. Nothing (baseline)
2. `class_weight="balanced"` (DT, MLP via sample weights, KNN doesn't support it)
3. SMOTE on the training split only (`imblearn`), applied **after** one-hot encoding

Since the metric is accuracy, balancing may not help, and that is a valid result to report with the numbers.

---

## 9. Step 6: Genetic algorithm

Goal: find a binary mask over the preprocessed columns that maximizes **Decision Tree accuracy on the validation set** (required by the brief). The same features can be reused for KNN and MLP.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def fitness(mask, Xtr, ytr, Xva, yva):
    if mask.sum() == 0:
        return 0.0
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt.fit(Xtr[:, mask.astype(bool)], ytr)
    return dt.score(Xva[:, mask.astype(bool)], yva)

def run_ga(Xtr, ytr, Xva, yva, pop_size=40, generations=40,
           p_cx=0.8, p_mut=None, tour=3, elite=2, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = Xtr.shape[1]
    p_mut = p_mut or 2.0 / n                    # about 2 bit flips per child
    pop = rng.integers(0, 2, size=(pop_size, n))
    history = []
    for g in range(generations):
        fit = np.array([fitness(ind, Xtr, ytr, Xva, yva) for ind in pop])
        history.append((fit.max(), fit.mean()))
        order = np.argsort(-fit)
        new = [pop[i].copy() for i in order[:elite]]          # elitism
        while len(new) < pop_size:
            def pick():
                idx = rng.integers(0, pop_size, size=tour)
                return pop[idx[np.argmax(fit[idx])]]
            a, b = pick().copy(), pick().copy()
            if rng.random() < p_cx:                           # two-point crossover
                i, j = sorted(rng.integers(1, n, size=2))
                a[i:j], b[i:j] = b[i:j].copy(), a[i:j].copy()
            for child in (a, b):
                flip = rng.random(n) < p_mut                  # bit-flip mutation
                child[flip] ^= 1
                new.append(child)
        pop = np.array(new[:pop_size])
    fit = np.array([fitness(ind, Xtr, ytr, Xva, yva) for ind in pop])
    best = pop[np.argmax(fit)].astype(bool)
    return best, history
```

Why these settings (be ready to explain):

- **Mutation about 1/n per gene.** Last year's team used 0.2, which with hundreds of features flips about 20% of bits and makes the search nearly random.
- **Elitism** guarantees the best solution is never lost.
- **Decision Tree fitness** is cheap with about 2.5k rows, so you can afford 40 x 40 evaluations.
- **Fixed seed** means reproducible selection.
- The GA tunes to the validation set, so its validation accuracy is slightly optimistic. That is why the 15% test split stays untouched.

Outputs to save: convergence plot (best and mean fitness per generation), number of features before/after, the list of selected feature names, and accuracy with all features vs GA features. Save the mask:

```python
import joblib
joblib.dump({"mask": best, "names": list(feature_names[best])}, "outputs/models/ga_mask.joblib")
```

Optionally run the GA with 3 different seeds and compare. If the result is stable, say so.

---

## 10. Step 7: Models + hyper-parameter tuning

Use the GA-selected columns: `Xtr_s = Xtr[:, mask]` (same for val/test).

Tune with `GridSearchCV` (or `RandomizedSearchCV` for the MLP) using stratified CV on the 70% train split. Use the validation split for model comparison and the test split once at the end.

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

cv = StratifiedKFold(5, shuffle=True, random_state=42)

searches = {
  "KNN": GridSearchCV(KNeighborsClassifier(), {
      "n_neighbors": [3, 5, 7, 9, 11, 15, 21],
      "weights": ["uniform", "distance"],
      "metric": ["euclidean", "manhattan"]}, cv=cv, scoring="accuracy", n_jobs=-1),
  "DecisionTree": GridSearchCV(DecisionTreeClassifier(random_state=42), {
      "criterion": ["gini", "entropy"],
      "max_depth": [3, 4, 5, 6, 8, 10, None],
      "min_samples_leaf": [1, 3, 5, 10, 20],
      "class_weight": [None, "balanced"]}, cv=cv, scoring="accuracy", n_jobs=-1),
  "MLP": GridSearchCV(MLPClassifier(max_iter=500, early_stopping=True, random_state=42), {
      "hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
      "alpha": [1e-4, 1e-3, 1e-2],
      "learning_rate_init": [1e-3, 5e-3],
      "activation": ["relu", "tanh"]}, cv=cv, scoring="accuracy", n_jobs=-1),
}
for name, gs in searches.items():
    gs.fit(Xtr_s, ytr)
    print(name, gs.best_params_, round(gs.best_score_, 4))
```

Save `gs.cv_results_` as CSV in `outputs/results/` so the report can show the search space and the results.

---

## 11. Step 8: Evaluation

For every tuned model, report on **validation** (for comparison) and **test** (final, once):

- Accuracy (the official metric)
- Macro precision / recall / F1 (`average="macro"`, since the target has 3 classes)
- Per-class report (`classification_report`)
- 3x3 confusion matrix (`ConfusionMatrixDisplay`)

Also report:
- Accuracy with **all features vs GA features** for the Decision Tree
- Accuracy **with vs without** imbalance handling
- Which model is best and why. Expect Enrolled to be the hardest class; say so with the numbers.

Compare against two baselines: always-Graduate (about 50%) and the starter decision tree (about 0.73).

---

## 12. Step 9: Kaggle submission

```python
import pandas as pd, joblib

test = pd.read_csv("data/raw/test.csv")
test_clean = add_features(mark_garbage_as_nan(test))
Xk = pre.transform(test_clean.drop(columns=["id"]))[:, mask]   # SAME fitted preprocessor + mask

final_model = best_model                                       # chosen on validation
# Optional final step: refit on ALL labelled rows (train+val+test splits)
# using the SAME fitted preprocessor and mask:
# final_model.fit(np.vstack([Xtr_s, Xva_s, Xte_s]), np.concatenate([ytr, yva, yte]))

pred = le.inverse_transform(final_model.predict(Xk))           # back to strings
sub = pd.DataFrame({"id": test["id"], "Target": pred})
sub.to_csv("outputs/submissions/submission_YYYYMMDD_v1.csv", index=False)

sample = pd.read_csv("data/raw/sample_submission.csv")
assert list(sub.columns) == ["id", "Target"]
assert len(sub) == len(sample) == 885
assert (sub["id"].values == sample["id"].values).all()
assert sub["Target"].isin(["Graduate", "Dropout", "Enrolled"]).all()
```

Important:
- **Do not refit the preprocessor on all data** if you use a GA mask, because the one-hot columns could change and the mask would point at the wrong columns. Keep the preprocessor fitted on the 70% split, and only refit the model if you choose to.
- Never submit numbers or probabilities, and always `index=False`.
- Submit only through the team account.
- The public leaderboard uses half of `test.csv`; the private half decides the ranking. Don't chase the public score. Trust your own validation.

Keep a log (`outputs/submissions/submission_log.md`):

| Date | Who | File | Model + params | Val acc | Public score | Notes |
|---|---|---|---|---|---|---|
| | | | | | | |

---

## 13. Step 10: Export `pipeline.py` (final deliverable)

The brief requires a Python file that runs everything from the raw CSVs to the final metrics and `submission.csv`. You get it by exporting the notebooks. Do this last, once the notebooks are final.

1. Convert both notebooks:
   ```bash
   jupyter nbconvert --to script notebooks/01_phase1_eda_preprocessing.ipynb
   jupyter nbconvert --to script notebooks/02_phase2_ga_models_kaggle.ipynb
   ```
2. Merge them in order (Phase 2 needs Phase 1's outputs), then remove the duplicate imports and the repeated config cell:
   ```bash
   cat notebooks/01_phase1_eda_preprocessing.py notebooks/02_phase2_ga_models_kaggle.py > pipeline.py
   ```
3. Clean up what breaks outside Jupyter:
   - Remove `get_ipython().run_line_magic(...)` lines (from `%matplotlib inline`) and `!pip install` lines.
   - Replace `display(x)` with `print(x)`.
   - Replace `plt.show()` with `plt.savefig("outputs/figures/name.png"); plt.close()`, and add `import matplotlib; matplotlib.use("Agg")` at the top so no plot windows block the run.
   - Keep paths relative to the project root.
   - Put heavy settings (`POP_SIZE`, `GENERATIONS`, grid sizes) at the top so you can shrink them for a quick test run.
4. Run it: `python pipeline.py`. It must clean, split, preprocess, run the GA, tune KNN/DT/MLP, print accuracies, and write `submission.csv` plus the figures and tables into `outputs/`.
5. Test on a clean setup: delete `outputs/`, create a fresh virtual environment, install `requirements.txt`, and run `python pipeline.py`. If it finishes without errors, the file you hand in is valid. Keep the runtime to minutes, not hours.

If you change a notebook after exporting, redo steps 1-3. That is the only extra maintenance this approach needs.

---

## 14. Report outline

1. **Introduction**: problem, use case (early-warning system), dataset, goal
2. **EDA and sanity checks**: class balance, distributions, range-check table, train vs test
3. **Preprocessing**: missing values, garbage values, duplicates, outliers, encoding, scaling. Each with *why*
4. **Feature engineering**: each new feature and its rationale
5. **Data splitting**: 70/15/15 stratified, leakage prevention
6. **Class imbalance**: what you tried and the measured effect
7. **Genetic algorithm**: representation, fitness, parameters, convergence plot, selected features
8. **Models and hyper-parameter tuning**: search spaces, best parameters
9. **Evaluation**: accuracy table, confusion matrices, comparison, best model
10. **Kaggle**: submissions table, public score, what you learned
11. **Limitations and future work**
12. **Team contributions**

Rules for a good report: every choice is stated with its assumption, every number appears with a table or figure, captions match their figures, and validation and test results are never mixed up.

---

## 15. Discussion prep (be ready to answer)

- Why did you split before preprocessing? What is leakage?
- Why median instead of mean? Why cap instead of delete outliers?
- Why one-hot for `Course` and not label encoding? What does `min_frequency` do?
- How did you decide what counts as a garbage value? Why is a grade of 0 valid?
- Why scale for KNN and MLP but not trees?
- Explain your GA: chromosome, fitness, selection, crossover, mutation, elitism. Why this mutation rate?
- Why does the GA's validation accuracy overestimate performance?
- What did the grid search try and what won? Why `accuracy` as the scoring metric?
- Which class is hardest and why? What would you do about it?
- Why might private-leaderboard accuracy differ from public?

---

## 16. Common mistakes checklist

- [ ] Fitting imputer/scaler/encoder on all data before splitting
- [ ] Forgetting to apply the same fitted preprocessor to `test.csv`
- [ ] Using `id` as a feature
- [ ] Treating code columns (`Course`, `Nacionality`...) as numbers
- [ ] Removing grade 0 as "garbage"
- [ ] Looking at the 15% test split while tuning
- [ ] Submitting numeric labels, probabilities, or a file with an index column
- [ ] Submitting individually instead of as the team
- [ ] Wasting the 4 daily submissions on untested ideas
- [ ] No random seed, so results change on every run
- [ ] Handing in a notebook with stale outputs or hidden state (always Restart and Run All first)
- [ ] `pipeline.py` out of sync with the final notebooks
- [ ] Report numbers that don't match the code's output
- [ ] Repo public or code shared outside the team

---

## 17. Final submission checklist

- [ ] Both notebooks run top to bottom after Restart and Run All, with outputs visible
- [ ] `pipeline.py` (exported from the notebooks) runs from scratch on a clean environment
- [ ] `requirements.txt` is complete
- [ ] Report includes every step, the assumptions, and all required figures/tables
- [ ] All three models tuned with grid/random search and compared by accuracy
- [ ] GA results and feature list documented
- [ ] Best Kaggle `submission.csv` uploaded by the team before 20 Dec 11:30 PM
- [ ] Moodle submission done (`pipeline.py` + notebooks + report), well before the deadline