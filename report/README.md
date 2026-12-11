# Report documentation

Markdown notes that record **what each phase produces and what it reached**, with the numbers
taken from actual notebook/pipeline runs. They are the source material for the final
`report.docx`/`.tex`, not a replacement for it.

| File | Covers | Status |
|---|---|---|
| [`phase1.md`](phase1.md) | EDA, cleaning, feature engineering, split, preprocessing (guide steps 2–5) | in progress |
| [`phase2.md`](phase2.md) | Genetic algorithm, models, tuning, evaluation, Kaggle (guide steps 6–9) | not started |
| `figures/` | copies of the figures used in the final report | empty |

## Rules for editing these files

1. **Every number must come from a run** of the notebook or `pipeline.py`. No estimates, no
   placeholders that look like results.
2. When a section is not implemented yet, say so explicitly instead of leaving a blank table
   that could be mistaken for a result.
3. Keep the phase documents in sync with the notebooks: if a cell changes its output, update
   the matching paragraph here.
4. Paths are relative to the project root.

## Where the outputs live

| Folder | Contents | Committed |
|---|---|---|
| `outputs/figures/` | every plot used in the report | yes |
| `outputs/results/` | range checks, tuning results, metric tables (CSV) | yes |
| `outputs/models/` | fitted preprocessor, encoders, splits, GA mask (`.joblib`) | no — git-ignored, shared directly |
| `outputs/submissions/` | submission CSVs + `submission_log.md` | yes |

## Reproducing every number

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
python setup_check.py          # environment + data sanity
jupyter lab                    # open notebooks/, Kernel > Restart & Run All
```
