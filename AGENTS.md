# AGENTS.md

Guidance for AI coding agents working in this repository. Read this file before changing
anything. `PROJECT_GUIDE.md` holds the detailed project plan; `TEAM_SPLIT.md` holds ownership;
`docs/About the Project.md` is the official brief. This file records the decisions already made
and the contracts the code and notebooks must follow.

## 1. Read before editing

1. `PROJECT_GUIDE.md` - full workflow, steps 1-10, checklists.
2. `TEAM_SPLIT.md` - Phase 1 / Phase 2 ownership and hand-offs.
3. `docs/About the Project.md` - column dictionary, valid ranges, requirements.
4. `README.md` - setup, data quirks, working order.
5. This file - agent rules and artifact contracts.

## 2. Non-negotiable rules

- The repo is **private**. Never share code, data or results outside the team.
- **No external data**, including the original UCI/Kaggle versions of this dataset.
- **Never commit** `data/raw/`, `outputs/models/`, `*.joblib`, `.venv/` or notebook checkpoints.
  They are git-ignored; share files with teammates directly.
- **Never modify** `data/raw/*.csv`. The raw files are read-only inputs.
- **Never fabricate results.** Every metric, table or figure must come from an actual run.
- **Never weaken checks** to make CI pass: do not edit `.gitignore`, the CI workflow, the
  scripts in `scripts/`, or submission asserts to bypass a failure.
- Do not create a `src/` folder. Helper functions live as cells inside the notebooks.
- One editor per notebook at a time. Do not rewrite or reorder a teammate's cells.
- Agents do not submit to Kaggle (team account required). They generate and validate the CSV.
- Do not `pip install` into the global Python. Use the project `.venv`.

## 3. Repository map

```
data/raw/                  raw CSVs, git-ignored (never edit)
notebooks/01_...ipynb      Phase 1: steps 2-5 (EDA, cleaning, features, split, preprocessing)
notebooks/02_...ipynb      Phase 2: steps 6-9 (GA, models, tuning, evaluation, Kaggle)
outputs/figures/           every plot used in the report
outputs/models/            fitted artifacts, git-ignored
outputs/results/           CSV tables (range checks, tuning, metrics)
outputs/submissions/       submission_YYYYMMDD_vN.csv + submission_log.md
scripts/                   CI helpers (repo, notebook, fixture and submission checks)
setup_check.py             local environment/data verification
pipeline.py                final deliverable, exported from the notebooks (not created yet)
```

## 4. Environment and local checks

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
python setup_check.py
```

Run before every commit / PR:

```powershell
python scripts/check_repo.py
python scripts/check_notebooks.py
ruff check .
python setup_check.py
```

`scripts/make_fixture.py` writes **synthetic** CSVs with the real schema. It refuses to
overwrite an existing `data/raw/train.csv` unless `--force`. Never use synthetic data for
reported metrics or Kaggle submissions; it exists for CI smoke tests only.

## 5. Canonical data flow (never reorder)

```
load_raw -> mark_garbage_as_nan -> add_features -> split -> pre.fit on train only
```

- `load_raw()` strips header whitespace. Use it; do not call `pd.read_csv` directly for the raw files.
- `mark_garbage_as_nan(df)` applies fixed rules and learns nothing, so it runs before the split
  and identically on train and `test.csv`.
- `add_features(df)` is row-wise only, no fitting, every division guarded.
- Split `train.csv` into **70% train / 15% validation / 15% test**, stratified on `Target`,
  `RANDOM_STATE = 42`.
- Fit the preprocessor (`pre`) on `X_train` only. Apply the same fitted object to validation,
  test and `test.csv`.
- The 15% test split is touched **exactly once**, at the end of Phase 2.
- Fit the `LabelEncoder` on the training targets only.

Anything learned from data (imputation values, IQR caps, one-hot categories, scaler stats)
must never be fitted on validation/test/all data. This is leakage and is a discussion question.

## 6. Data facts and quirks

- The raw header for the daytime column is `Daytime/evening attendance\t` (trailing tab).
  `load_raw()` strips it; the clean name in `BINARY` is `Daytime/evening attendance`.
- The raw data contains intentional blanks and garbage values, e.g. grades outside 0-200,
  `Age at enrollment = 999`, negative curricular-unit counts. Cleaning must handle them;
  do not "fix" the raw files.
- A semester grade of `0` is **valid** (student approved no units). Never delete it.
- Valid ranges: binary columns only 0/1; `Marital status` 1-6; previous/admission grades
  0-200; semester grade averages 0-20; counts are integers >= 0.
- Macro columns (`Unemployment rate`, `Inflation rate`, `GDP`) take ~10 distinct values and
  behave like a period indicator. Negative inflation/GDP is normal.
- Class counts in `train.csv`: Graduate 1767 (49.9%), Dropout 1137 (32.1%), Enrolled 635
  (17.9%). `Enrolled` is the hardest class; expect that in the metrics.
- `test.csv` has no labels. Never invent or infer them.

## 7. Phase contracts and artifact names

Notebook 01 must expose these variables and save the artifacts; Notebook 02 loads them and
must not depend on Notebook 01 variable state.

| Artifact | Path | Contents |
|---|---|---|
| Preprocessor | `outputs/models/preprocessor.joblib` | fitted `pre` (`ColumnTransformer`) |
| Label encoder | `outputs/models/label_encoder.joblib` | fitted `le` (`LabelEncoder`) |
| Feature names | `outputs/models/feature_names.joblib` | `list[str]` from `pre.get_feature_names_out()` |
| Splits | `outputs/models/splits.joblib` | dict with `Xtr, Xva, Xte, ytr, yva, yte` (processed arrays) |
| GA mask | `outputs/models/ga_mask.joblib` | dict with `mask` (bool array) and `names` (selected features) |
| GA convergence | `outputs/results/ga_convergence.csv` | best and mean fitness per generation |
| Model comparison | `outputs/results/model_comparison.csv` | tuning + validation/test metrics |
| CV results | `outputs/results/cv_results_<model>.csv` | each search's `cv_results_` |
| Submission | `outputs/submissions/submission_YYYYMMDD_vN.csv` | `id,Target` (885 rows) |

Variable names used across the team: `Xtr, Xva, Xte, ytr, yva, yte, pre, le, feature_names,
mask, best_model`.

## 8. Notebook rules

- Notebook-first: every section is a markdown heading, a short "decision and why" markdown
  cell, then code.
- Code must also run as a script: no `%magic`, no `!pip`, no `get_ipython()`, use `print()`
  instead of `display()`.
- Save every figure with `plt.savefig("outputs/figures/<name>.png")` before closing it.
- Use paths relative to the project root; never hard-code `C:\Users\...` or `/home/...`.
- Keep Notebook 02 independent: load Phase 1 artifacts from `outputs/models/`.
- No committed error outputs. **Kernel > Restart & Run All** before every discussion, commit
  and PR. CI fails on error outputs or non-monotonic execution counts.
- CI also enforces the hand-off contract once a notebook has real code; the skeleton phase is
  exempt.

## 9. Modeling requirements

- **Genetic algorithm**: chromosome = binary mask over preprocessed columns; fitness =
  Decision Tree accuracy on the validation split. Use population 40, generations 40,
  two-point crossover 0.8, bit-flip mutation ~`2/n` (never 0.2), tournament 3, elitism 2,
  seed 42. Save the convergence plot, feature count before/after and selected names.
- **Models (all three required)**: KNN, Decision Tree, MLP.
- **Tuning**: grid search, or random search for the MLP, with stratified 5-fold CV on the
  70% train split, `scoring="accuracy"`. Save every `cv_results_`.
- **Evaluation**: accuracy (official metric), macro precision/recall/F1,
  `classification_report`, and a 3x3 confusion matrix. Compare on validation; evaluate the
  final chosen model on the 15% test split once.
- Also report: all features vs GA features (Decision Tree at minimum), imbalance handling
  on/off (`class_weight="balanced"`, SMOTE on the training split only after one-hot),
  and baselines (always-Graduate ~50%, starter tree ~0.73).
- Never tune or select on the 15% test split.

## 10. Kaggle and submissions

- Join the official team before submitting; only the team account submits.
- Team limit: **4 submissions/day**; log every upload in `outputs/submissions/submission_log.md`.
- Submission file: exactly `id,Target`, 885 rows, ids in `sample_submission.csv` order,
  labels are the strings `Graduate`, `Dropout`, `Enrolled` (never numbers/probabilities),
  written with `index=False`.
- Always apply the same `mark_garbage_as_nan` -> `add_features` -> fitted `pre` -> GA mask to
  `test.csv`. Never refit the preprocessor on all data when using a GA mask.
- Validate with `python scripts/check_submission.py` before handing the file to the submitter.

## 11. CI

`.github/workflows/ci.yml` runs on pushes/PRs to `main`:

| Job | Checks |
|---|---|
| `Repo + notebook hygiene` | no tracked data/models/checkpoints, required files, notebook structure, no magics, outputs ordering |
| `Lint` | `ruff check .` and byte-compilation |
| `Schema contract on synthetic data` | fixture generation + `setup_check.py` |
| `Pipeline smoke test` | runs `python pipeline.py --smoke` on synthetic data, validates the submission (skipped until `pipeline.py` exists) |

CI never sees the real data, so it cannot measure accuracy or detect leakage. Those remain
manual checks. Fix the root cause of a failure; never bypass a check.

## 12. `pipeline.py`

- Final deliverable: exported from both notebooks, runs from the raw CSVs end to end
  (cleaning, features, split, GA, tuning, evaluation, submission).
- Must support `python pipeline.py --smoke`, which shrinks heavy settings (GA population /
  generations, grid sizes, MLP iterations) so CI finishes in minutes. Default mode stays the
  full deliverable.
- No magics, no `!pip`, `print()` not `display()`, `matplotlib.use("Agg")`, `savefig` every
  figure, paths relative to the project root.
- Keep it in sync with the final notebooks. If a notebook changes after export, re-export.

## 13. Working protocol

- Plan before multi-file or structural changes; keep diffs small and focused.
- Do not reformat unrelated code or reorder notebook cells.
- Run the local checks and report their exact output; do not claim success without running them.
- Update report numbers only from actual pipeline/notebook output.
- If a requirement is ambiguous, check `PROJECT_GUIDE.md` and `docs/About the Project.md`
  first, then ask instead of guessing.
- Never commit or push directly to `main` in the final days; use a branch and a PR.

## 14. Definition of done

- [ ] `python scripts/check_repo.py`, `python scripts/check_notebooks.py`, `ruff check .` and
      `python setup_check.py` pass.
- [ ] Both notebooks pass Kernel > Restart & Run All with no error outputs.
- [ ] Artifacts from section 7 exist and load in Notebook 02.
- [ ] All three models tuned and compared by accuracy; GA results documented.
- [ ] Submission validates and is logged; the team (not the agent) uploads it.
- [ ] `pipeline.py` runs end to end (and `--smoke` passes in CI).
- [ ] Report numbers match the actual output.
