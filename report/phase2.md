# Phase 2 — Genetic algorithm, models, tuning, evaluation and Kaggle

**Status:** not started (as of 11 December 2026; planned for 14–19 December)
**Notebook:** `notebooks/02_phase2_ga_models_kaggle.ipynb`
**Guide coverage:** steps 6–9 of `PROJECT_GUIDE.md`

> Phase 2 has not been run yet, so this document contains the plan and the output contract only.
> **No accuracy, tuning or leaderboard numbers exist at this point.** Every table below is
> marked pending and will be filled from actual notebook/pipeline output.

---

## 1. Purpose

Phase 2 selects features with a genetic algorithm, tunes the three required classifiers,
compares them on validation accuracy, evaluates the winner on the held-out 15% test split
once, and produces the Kaggle submission plus the figures and tables the report needs. It ends
with `pipeline.py`, exported from both phases, which reproduces the whole pipeline from the
raw CSVs.

Phase 2 loads Phase 1 artifacts from `outputs/models/` and must not depend on
`notebooks/01_*.ipynb` being open or executed.

---

## 2. Planned outputs

| Output | Path | Contents | State |
|---|---|---|---|
| GA mask | `outputs/models/ga_mask.joblib` | dict with `mask` (bool array) and selected `names` | pending |
| GA convergence | `outputs/results/ga_convergence.csv` | best and mean fitness per generation | pending |
| CV results per model | `outputs/results/cv_results_<model>.csv` | each search's `cv_results_` | pending |
| Model comparison | `outputs/results/model_comparison.csv` | validation/test metrics per model | pending |
| Confusion matrices | `outputs/figures/*.png` | 3×3 matrix per tuned model | pending |
| Convergence plot | `outputs/figures/ga_convergence.png` | best and mean fitness per generation | pending |
| Submission | `outputs/submissions/submission_YYYYMMDD_vN.csv` | `id,Target`, 885 rows, string labels | pending |
| Submission log | `outputs/submissions/submission_log.md` | date, file, model, val acc, public score | log exists, no rows yet |
| End-to-end script | `pipeline.py` | run from raw CSVs to metrics + submission; `--smoke` mode | not created |

---

## 3. Method plan

### 3.1 Genetic algorithm

| Element | Setting |
|---|---|
| Chromosome | binary mask over the preprocessed columns |
| Fitness | Decision Tree accuracy on the validation split |
| Population / generations | 40 / 40 |
| Crossover | two-point, probability 0.8 |
| Mutation | bit flip, probability ≈ 2/n (never 0.2) |
| Selection | tournament, size 3 |
| Elitism | 2 individuals |
| Seed | 42 |

Reported: convergence curve, feature count before/after, the selected feature names, and the
reason the GA's validation accuracy is optimistic (it is fitted to the validation split, which
is why the 15% test split stays untouched until the end).

### 3.2 Models and tuning

| Model | Search | Search space (planned) |
|---|---|---|
| KNN | `GridSearchCV` | `n_neighbors` 3–21, `weights` uniform/distance, `metric` euclidean/manhattan |
| Decision Tree | `GridSearchCV` | `criterion` gini/entropy, `max_depth` 3–None, `min_samples_leaf` 1–20, `class_weight` None/balanced |
| MLP | `RandomizedSearchCV` | `hidden_layer_sizes` (32)…(128, 64), `alpha` 1e-4…1e-2, `learning_rate_init`, `activation` relu/tanh, early stopping |

All searches use stratified 5-fold CV on the 70% training split with `scoring="accuracy"`;
each `cv_results_` is saved. Models are compared on **validation** accuracy; the 15% test split
is evaluated once, at the end.

### 3.3 Evaluation and required comparisons

- Accuracy (official metric), macro precision/recall/F1, per-class `classification_report`,
  and a 3×3 confusion matrix — validation for comparison, test for the final model.
- Decision Tree (at minimum) with all features vs GA-selected features.
- Imbalance handling on/off on validation accuracy: none vs `class_weight="balanced"` vs SMOTE
  applied to the training split only, after one-hot encoding.
- Baselines: always-Graduate (Phase 1 measured **0.4993** on train) and the starter decision
  tree (~0.73).

No Phase 2 comparison table can be filled until those runs exist.

---

## 4. Results

**None yet.** No GA run, no tuned model and no submission has been executed in this phase, so
the following table has no numbers to show and is deliberately left empty.

| Model | Features | Best params | CV accuracy | Validation accuracy | Test accuracy | Macro F1 |
|---|---|---|---|---|---|---|
| KNN | — | pending | pending | pending | pending | pending |
| Decision Tree | — | pending | pending | pending | pending | pending |
| MLP | — | pending | pending | pending | pending | pending |

Kaggle: no submission has been uploaded; `outputs/submissions/` holds only `.gitkeep` and the
empty log.

---

## 5. Kaggle rules to respect

- Submit **as the team only**; the team account is the single submitter.
- Limit: **4 submissions/day** for the whole team; log every upload in
  `outputs/submissions/submission_log.md`.
- File format: exactly `id,Target`, 885 rows, ids in `sample_submission.csv` order, labels the
  strings `Graduate`, `Dropout`, `Enrolled`, written with `index=False`.
- `test.csv` must go through the same `mark_garbage_as_nan` → `add_features` → fitted `pre` →
  GA mask as the training data. The preprocessor is never refitted on all data when a GA mask
  is used, because the one-hot columns could change and the mask would point at the wrong
  columns.
- Validate with `python scripts/check_submission.py` before handing the file to the submitter.

---

## 6. `pipeline.py`

The final deliverable, exported from both notebooks, must run from the raw CSVs end to end
(cleaning, features, split, GA, tuning, evaluation, submission) with:

- no magics, no `!pip`, `print()` instead of `display()`;
- `matplotlib.use("Agg")` and a `savefig` for every figure;
- paths relative to the project root;
- `python pipeline.py --smoke`, which shrinks the GA and search sizes so CI finishes in minutes,
  while default mode stays the full deliverable.

CI runs the smoke mode on synthetic data once the file exists and validates the submission it
writes.

---

## 7. Reproducing Phase 2 (once implemented)

```powershell
.venv\Scripts\activate
jupyter lab                              # notebooks/02_... -> Restart & Run All
python scripts/check_submission.py       # newest submission file
python pipeline.py --smoke               # quick end-to-end check
```
