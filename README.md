# Student Dropout & Academic Success Prediction

[![CI](https://github.com/Mahmoud7111/Student-Dropout_AI-MIU/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahmoud7111/Student-Dropout_AI-MIU/actions/workflows/ci.yml)

AI course team project + Kaggle competition. Three-class classification
(`Graduate` / `Dropout` / `Enrolled`) on 3,539 labelled students, with 885 unlabelled
test students.

**Deadline: 20 Dec 2026, 11:30 PM.** Phase 1 (EDA + preprocessing) is discussed in the
final lecture week, so it must be ready first.

| Document | What it contains |
|---|---|
| [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) | Full step-by-step plan, decisions, checklists |
| [`TEAM_SPLIT.md`](TEAM_SPLIT.md) | Who owns what (5 devs, Phase 1 + Phase 2) |
| [`AGENTS.md`](AGENTS.md) | Rules and contracts for AI coding agents |
| [`docs/About the Project.md`](docs/About%20the%20Project.md) | Official brief, column dictionary, requirements |

## Setup

This project uses a **venv** (Python's built-in virtual environment), as required by
`PROJECT_GUIDE.md`. The `.venv/` folder is machine-specific and git-ignored; what the team
shares is `requirements.txt`.

> **Raw data is git-ignored.** `data/raw/` (`train.csv`, `test.csv`, `sample_submission.csv`)
> is excluded by `.gitignore` so it cannot leak if the repo is ever made public. Git only
> tracks the empty `data/raw/.gitkeep` placeholder — get the CSVs from a teammate and place
> them in `data/raw/` yourself; `setup_check.py` will confirm they are there.

### Create the environment

Windows (PowerShell), from the project root:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python setup_check.py
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_check.py
```

`setup_check.py` verifies the Python version, every required package, the raw files, the
column names, the class counts and the folder layout. A healthy setup ends with:

```
SETUP OK: environment, data and folders are ready.
```

### Activate / deactivate / verify

```powershell
.venv\Scripts\activate        # Windows
deactivate                    # leave the environment (both platforms)
```

```bash
source .venv/bin/activate     # macOS / Linux
```

```powershell
where python                                   # must point inside .venv\Scripts
python -c "import sys; print(sys.prefix)"      # confirms the active environment
pip list                                       # installed packages
```

If PowerShell refuses to run the activation script:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Rebuild from scratch

```powershell
deactivate
Remove-Item -Recurse -Force .venv
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Jupyter / VS Code

Open Jupyter from the project root **with the environment active**:

```bash
jupyter notebook
```

In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → pick
`.venv\Scripts\python.exe`. For the classic Jupyter UI, register the kernel once:

```powershell
python -m ipykernel install --user --name student-dropout --display-name "Python (student-dropout)"
```

Check inside the notebook that the kernel is the venv: `import sys; print(sys.executable)`.

### Common pitfalls

- Activating the venv in one terminal but starting Jupyter from another → wrong kernel and
  `ModuleNotFoundError`. Always check `sys.executable`.
- Installing without activating → packages land in the global Python and "disappear" inside `.venv`.
- Committing `.venv/`, raw CSVs or `*.joblib` → already blocked by `.gitignore`.
- Using `pip freeze > requirements.txt` → pins hundreds of transitive packages; keep the short
  hand-written list.
- One environment per project, not one global environment for every course.

## Checks (CI)

GitHub Actions runs on every push/PR to `main` (see `.github/workflows/ci.yml`):

- **Repo + notebook hygiene** — no tracked raw data, models or checkpoints; required files;
  no magics/`!pip`/`display()`; no error outputs; ordered execution counts.
- **Lint** — `ruff check .` over Python files and notebook code cells.
- **Schema contract** — generates a synthetic fixture and runs `setup_check.py`.
- **Pipeline smoke** — automatically runs `python pipeline.py --smoke` on synthetic data and
  validates the submission once `pipeline.py` exists (skipped until then).

Run the same checks locally:

```powershell
pip install -r requirements-dev.txt
python scripts/check_repo.py
python scripts/check_notebooks.py
ruff check .
python setup_check.py
```

`python scripts/make_fixture.py` creates **synthetic** CSVs with the real schema for CI and
smoke tests. It refuses to overwrite existing data unless `--force`, and synthetic data must
never be used for reported metrics or Kaggle submissions. CI never sees the real data, so
accuracy and leakage checks stay manual.

## Layout

```
Student-Dropout_AI-MIU/
├── README.md
├── PROJECT_GUIDE.md
├── TEAM_SPLIT.md
├── AGENTS.md                          # rules and contracts for AI agents
├── requirements.txt
├── requirements-dev.txt               # ruff (developer/CI tooling)
├── pyproject.toml                     # ruff configuration
├── .gitignore
├── setup_check.py                     # verifies env + data, writes no project output
├── pipeline.py                        # created later, exported from the notebooks
├── .github/
│   └── workflows/
│       └── ci.yml                     # CI pipeline
├── scripts/
│   ├── check_repo.py                  # tracked-file / ignore-rule hygiene
│   ├── check_notebooks.py             # nbformat, script-safety, output policy
│   ├── make_fixture.py                # synthetic CSVs for CI (never for metrics)
│   └── check_submission.py            # validates the newest submission file
├── data/
│   └── raw/                           # CSVs, git-ignored (never edit)
├── notebooks/
│   ├── 01_phase1_eda_preprocessing.ipynb   # skeleton: steps 2-5
│   └── 02_phase2_ga_models_kaggle.ipynb    # skeleton: steps 6-9
├── outputs/
│   ├── figures/
│   ├── models/                        # preprocessor, le, splits, ga_mask (git-ignored)
│   ├── results/                       # range checks, tuning results, metrics
│   └── submissions/                   # submission_YYYYMMDD_vN.csv + submission_log.md
└── report/
    └── figures/
```

There is no `src/` folder: helper functions live as cells inside the notebooks.

## Data quirk (important)

The raw header for the daytime/evening column is `Daytime/evening attendance\t` — it has a
trailing tab. Always load through `load_raw()` in the notebook config cell, which strips
header whitespace. Without that, the name in `BINARY` will not match and the column silently
ends up in the numeric block.

The raw files also contain intentional blanks in several columns (e.g. `Gender`, `Debtor`,
`Mother's occupation`); those are missing values to inspect in Phase 1, not loading errors.

## Working order (do not change)

```
load_raw -> mark_garbage_as_nan -> add_features -> split -> pre.fit on train only
```

Anything learned from data (imputation, caps, encoders, scalers) is fitted on the 70% train
split only and applied unchanged to validation, test and `test.csv`.

## Notebook workflow

- One editor per notebook at a time; integrate through the Phase 1 / Phase 2 lead.
- Every section: markdown heading, a short "decision and why" cell, then code.
- Keep code script-safe: no `%magic`, no `!pip`, `print()` not `display()`, `savefig` every figure.
- **Kernel > Restart & Run All** before every discussion and commit.
- Notebook 02 loads Phase 1 artifacts from `outputs/models/`; it never relies on Notebook 01 variables.

## Team + Kaggle

- Keep the GitHub repo **private**; do not share code outside the team.
- Create/join the Kaggle team with the official name before any submission.
- Max 4 submissions/day for the whole team; log every submission in
  `outputs/submissions/submission_log.md`.
