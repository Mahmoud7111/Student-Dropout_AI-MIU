# Team Split (5 devs)

Referenced from `PROJECT_GUIDE.md` section 2.4. This file is the single source of truth for who does what. Fill in the names, then tick the boxes as tasks are done.

|Dev|Name|
|---|---|
|Dev 1||
|Dev 2||
|Dev 3||
|Dev 4||
|Dev 5||

## Ground rules

- Each notebook has **one editor at a time**. Work in your own copy (`01_phase1_<name>.ipynb`) and paste final cells into the main notebook through the integrator (Dev 1 in Phase 1, Dev 5 in Phase 2).
- Everyone works on a branch and opens a PR. No direct commits to `main` in the last days.
- **The professor wants the whole team in modeling.** So in Phase 2 every dev trains, tunes or evaluates at least one required model, and everyone must be able to explain the GA and all three models in the discussion.
- Each dev writes the report section for their own tasks (listed per dev). Dev 1 merges the report.

---

## Phase 1: EDA and preprocessing (notebook 01)

Goal: finish by **13 Dec** (discussion is in the final lecture week).

### The contract between devs (agree on day 1)

|Step|Owner|Output other devs rely on|
|---|---|---|
|Config + load|Dev 1|`train`, `test`, `CATEGORICAL_CODES`, `BINARY`, `RANDOM_STATE`|
|Garbage rules|Dev 2|`mark_garbage_as_nan(df)`|
|Feature engineering|Dev 4|`add_features(df)`|
|Split + preprocessing|Dev 5|`Xtr, Xva, Xte, ytr, yva, yte`, `pre`, `feature_names`, `le`, saved to `outputs/models/`|

Order of application: `mark_garbage_as_nan` -> `add_features` -> split -> `pre.fit` on train only.

### Dev 1: Setup, first look, integration (Phase 1 lead)

- [ ] Create the private repo, folders, `.gitignore`, `requirements.txt`; invite everyone (8 Dec)
- [ ] Create the Kaggle team with the official name, confirm all members joined (8 Dec)
- [ ] Notebook 01 skeleton: first cell (imports, seed, config, paths), one heading per section
- [ ] Section "First look": shapes, `info()`, null counts, duplicates excluding `id`, class balance, "always Graduate" baseline
- [ ] Decide and justify duplicate handling
- [ ] Integrate everyone's cells into notebook 01, then Restart and Run All
- [ ] Report: Introduction, first-look/duplicates/null findings

### Dev 2: Range checks and garbage values

- [ ] Build the range-check table: column, expected range, violations found, action
- [ ] Write `mark_garbage_as_nan(df)`: binary columns, `Marital status`, grades (0 to 200), semester averages (0 to 20, **0 is valid**), counts >= 0
- [ ] Logic checks: `approved` vs `enrolled`/`credited` per semester, extreme `Age at enrollment`
- [ ] Confirm macro columns have only about 10 distinct values and decide numeric vs period category
- [ ] Run the same checks on `test.csv` and report differences
- [ ] Report: range-check table and garbage-value decisions

### Dev 3: Exploratory plots and outliers

- [ ] Histograms and boxplots for numeric columns, save to `outputs/figures/`
- [ ] Target rate by `Course`, `Scholarship holder`, `Tuition fees up to date`, `Debtor`
- [ ] Correlation heatmap with encoded target
- [ ] Train vs test distribution comparison
- [ ] Missing-value pattern (random or not)
- [ ] Outlier findings: which columns need capping, and a proposed `k` for the Winsorizer (hand to Dev 5)
- [ ] Report: EDA section with captioned figures

### Dev 4: Feature engineering, encoding, imbalance

- [ ] Write `add_features(df)` (approval rates, evals per unit, totals, changes), guard every division
- [ ] Extra ideas, each kept only if you can explain why it matters: grouped parent qualification/occupation, age bands
- [ ] Encoding decision for the code columns (one-hot vs grouping, `min_frequency`), with reasons
- [ ] Imbalance check for Phase 1: class shares, what "balanced" would change (the experiments themselves are in Phase 2)
- [ ] Quick sanity test: new features are not constant and have no inf/NaN from division
- [ ] Report: feature engineering and encoding sections

### Dev 5: Split and preprocessing pipeline

- [ ] 70/15/15 stratified split with `RANDOM_STATE`
- [ ] `Winsorizer` and `build_preprocessor` (impute, cap, scale, one-hot), fitted on train only
- [ ] Leakage check: confirm nothing is fitted before the split, and that val/test/`test.csv` use the same fitted `pre`
- [ ] `LabelEncoder` for Target
- [ ] Save `pre`, `le`, `feature_names` and the splits to `outputs/models/` so notebook 02 can load them
- [ ] Verify that `pre.transform(test_clean)` works on `test.csv`
- [ ] Report: split, preprocessing and leakage-prevention sections

---

## Phase 2: GA, modeling, evaluation, Kaggle (notebook 02)

Goal: **14 to 17 Dec** for models and first submissions, **18 to 19 Dec** for export, report, rehearsal.

Everyone is in modeling. Each dev owns one model or modeling study, and all results go into the shared comparison table.

|Dev|Modeling ownership|
|---|---|
|Dev 1|Genetic algorithm + Decision Tree|
|Dev 2|KNN + GA stability|
|Dev 3|MLP|
|Dev 4|Imbalance study on all three models + evaluation metrics|
|Dev 5|Baselines, final comparison, Kaggle, `pipeline.py` export|

### Dev 1: Genetic algorithm and Decision Tree

- [ ] Implement `fitness` and `run_ga` (fitness = Decision Tree accuracy on validation)
- [ ] Convergence plot (best and mean per generation), selected feature names, count before/after
- [ ] Save the mask to `outputs/models/ga_mask.joblib` and share it with the team by **15 Dec**
- [ ] Tune Decision Tree with `GridSearchCV` on GA features, save `cv_results_` to `outputs/results/`
- [ ] Report: GA section (representation, fitness, parameters, why this mutation rate)

### Dev 2: KNN and GA stability

- [ ] Tune KNN with `GridSearchCV` on GA features, save `cv_results_`
- [ ] Run the GA with 3 seeds and compare selected features and fitness (stability)
- [ ] Table: Decision Tree and KNN with all features vs GA features
- [ ] Explain in the report why the GA's validation accuracy is optimistic
- [ ] Report: KNN tuning section and GA stability paragraph

### Dev 3: MLP

- [ ] Tune MLP with `RandomizedSearchCV` (or grid) on GA features, with early stopping
- [ ] Keep runtime reasonable and put search sizes at the top of the cell so they can be shrunk
- [ ] Save `cv_results_`, check convergence warnings
- [ ] Compare MLP on all features vs GA features
- [ ] Report: MLP tuning section (search space, best parameters)

### Dev 4: Imbalance study and evaluation

- [ ] Compare on validation accuracy for DT, KNN, MLP: nothing vs `class_weight="balanced"` vs SMOTE (training split only, after one-hot)
- [ ] Evaluation function used by everyone: accuracy, macro precision/recall/F1, `classification_report`, confusion matrix
- [ ] Per-class analysis: show Enrolled is the hardest class, with numbers
- [ ] Report: imbalance section and evaluation section

### Dev 5: Baselines, final comparison, Kaggle, export

- [ ] Baselines: always-Graduate and the starter decision tree
- [ ] Final comparison table of the three tuned models (validation, then the 15% test split **once**)
- [ ] Pick the final model on validation accuracy, state which classifier is best
- [ ] Kaggle: submission code with the assert checks, `submission_log.md`, one submitter, max 4 per day
- [ ] Export `pipeline.py` on 18 Dec (nbconvert, merge, remove magics, `savefig`), run it in a clean environment
- [ ] Report: Kaggle section, best-model conclusion

---

## Everyone, at the end

- [ ] Each dev reads the full report once and checks numbers against the notebook output
- [ ] Discussion rehearsal: each dev answers the questions in guide section 15 for their own part, plus one question on another dev's part
- [ ] Restart and Run All on both notebooks before submitting
- [ ] Moodle submission (`pipeline.py`, notebooks, report) and Kaggle final submission by **19 Dec**