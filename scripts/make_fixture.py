"""Generate a deterministic synthetic dataset with the project's exact schema.

CI has no access to the real (git-ignored) data, so every data-dependent job runs on
this fixture instead. The fixture mirrors the real column order, the trailing-tab header
quirk, the class counts, plausible ranges and a few garbage/NaN values, so cleaning code
is exercised the same way.

The data is synthetic. Never use it for reported metrics or Kaggle submissions.

Usage (from the project root):

    python scripts/make_fixture.py
    python scripts/make_fixture.py --force     # overwrite an existing train.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TRAIN_ROWS = 3539
TEST_ROWS = 885
CLASS_COUNTS = {"Graduate": 1767, "Dropout": 1137, "Enrolled": 635}
# Totals before the stratified split: train counts + the matching test share.
FULL_COUNTS = {"Graduate": 2209, "Dropout": 1421, "Enrolled": 794}

# Exact raw column order. The daytime column keeps the trailing tab from the real CSV
# so load_raw()/setup_check.py must strip headers to match.
FEATURES = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance\t",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

MARITAL = [1, 2, 3, 4, 5, 6]
MARITAL_P = [0.72, 0.16, 0.01, 0.06, 0.04, 0.01]
APPLICATION_MODES = [1, 2, 5, 7, 10, 15, 16, 17, 18, 26, 39, 42, 43, 44, 51, 53, 57]
COURSES = [33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254, 9500, 9556, 9670, 9773, 9853, 9991]
NATIONALITIES = [1, 2, 6, 11, 13, 14, 17, 21, 22, 24, 25, 26, 32, 41, 100, 101, 103, 105, 109]
PREVIOUS_QUALIFICATIONS = [1, 2, 3, 4, 5, 6, 9, 10, 12, 14, 15, 19, 38, 39, 40, 42, 43]
QUALIFICATIONS = [
    1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 19, 20, 22, 25, 26, 27, 29, 30, 31, 33,
    34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
]
OCCUPATIONS = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 90, 99, 122, 123, 132, 134, 135, 141, 143, 144,
    151, 152, 153, 171, 173, 181, 192, 193,
]
MACRO_PERIODS = [
    (7.6, 0.3, 1.74),
    (8.9, 1.4, 0.32),
    (9.4, 0.6, -1.70),
    (10.8, 2.6, -0.92),
    (11.1, 3.7, 0.79),
    (12.4, 2.8, 1.79),
    (12.7, 0.5, 2.02),
    (13.9, -0.3, -3.12),
    (15.5, -0.8, -4.06),
    (16.2, 1.4, 3.51),
]


def _binary(rng: np.random.Generator, n: int, prob: float, null_rate: float = 0.0):
    values = (rng.random(n) < prob).astype(float)
    if null_rate:
        values[rng.random(n) < null_rate] = np.nan
    return pd.array(values, dtype="Int64")


def _codes(
    rng: np.random.Generator,
    n: int,
    values: list[int],
    weights: list[float] | None = None,
    null_rate: float = 0.0,
):
    codes = rng.choice(np.asarray(values, dtype=float), size=n, p=weights)
    codes[rng.random(n) < null_rate] = np.nan
    return pd.array(codes, dtype="Int64")


def _floats(
    rng: np.random.Generator,
    n: int,
    mean: float,
    sd: float,
    low: float,
    high: float,
    null_rate: float = 0.0,
):
    values = np.clip(rng.normal(mean, sd, n), low, high)
    values[rng.random(n) < null_rate] = np.nan
    return values


def _semester(rng: np.random.Generator, n: int, ability: np.ndarray) -> dict[str, object]:
    enrolled = rng.integers(0, 9, n)
    pass_prob = np.clip(0.20 + 0.45 * ability, 0.02, 0.98)
    approved = rng.binomial(enrolled, pass_prob)
    credited = rng.binomial(enrolled, 0.04)
    evaluations = np.minimum(np.maximum(enrolled + rng.integers(0, 3, n), approved), 40)
    grade = np.where(
        approved > 0,
        np.clip(rng.normal(9.0 + 5.0 * ability, 2.5), 0.0, 20.0),
        0.0,
    )
    without = rng.integers(0, np.maximum(enrolled - approved, 0) + 1)

    def counts(values: np.ndarray, null_rate: float = 0.0):
        out = values.astype(float)
        if null_rate:
            out[rng.random(n) < null_rate] = np.nan
        return pd.array(out, dtype="Int64")

    return {
        "credited": counts(credited, 0.005),
        "enrolled": counts(enrolled, 0.005),
        "evaluations": counts(evaluations, 0.005),
        "approved": counts(approved, 0.005),
        "grade": grade,
        "without": counts(without, 0.005),
    }


def build_frame(seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = TRAIN_ROWS + TEST_ROWS
    ability = np.clip(rng.normal(0.0, 1.0, n), -2.5, 2.5)

    sem1 = _semester(rng, n, ability)
    sem2 = _semester(rng, n, ability)

    debtor = _binary(rng, n, 0.12, null_rate=0.02)
    tuition = _binary(rng, n, 0.86, null_rate=0.02)
    scholarship = _binary(rng, n, 0.25, null_rate=0.02)

    rate1 = np.asarray(sem1["approved"], dtype=float) / np.maximum(
        np.asarray(sem1["enrolled"], dtype=float), 1.0
    )
    rate2 = np.asarray(sem2["approved"], dtype=float) / np.maximum(
        np.asarray(sem2["enrolled"], dtype=float), 1.0
    )
    score = (
        0.90 * rate2
        + 0.35 * rate1
        + 0.10 * np.asarray(sem2["grade"], dtype=float) / 20.0
        + 0.04 * np.asarray(sem1["grade"], dtype=float) / 20.0
        + 0.12 * np.asarray(tuition, dtype=float)
        - 0.12 * np.asarray(debtor, dtype=float)
        + 0.08 * np.asarray(scholarship, dtype=float)
        + rng.normal(0.0, 0.25, n)
    )
    score = np.nan_to_num(score, nan=-1.0)
    order = np.argsort(-score, kind="stable")
    target = np.empty(n, dtype=object)
    n_grad = FULL_COUNTS["Graduate"]
    n_enrolled = FULL_COUNTS["Enrolled"]
    target[order[:n_grad]] = "Graduate"
    target[order[n_grad:n_grad + n_enrolled]] = "Enrolled"
    target[order[n_grad + n_enrolled:]] = "Dropout"

    periods = rng.integers(0, len(MACRO_PERIODS), n)
    unemployment = np.array([MACRO_PERIODS[i][0] for i in periods])
    inflation = np.array([MACRO_PERIODS[i][1] for i in periods])
    gdp = np.array([MACRO_PERIODS[i][2] for i in periods])

    gender = _binary(rng, n, 0.35, null_rate=0.02)
    age = np.clip(rng.normal(23.0, 6.0, n), 17, 70).round()
    age[rng.random(n) < 0.005] = 75  # plausible but extreme, to test the age check

    data = {
        "id": pd.array(rng.permutation(np.arange(1, 3 * n + 1))[:n], dtype="Int64"),
        "Marital status": _codes(rng, n, MARITAL, MARITAL_P, null_rate=0.005),
        "Application mode": _codes(rng, n, APPLICATION_MODES, null_rate=0.005),
        "Application order": _codes(rng, n, [0, 1, 2, 3, 4, 5, 6], null_rate=0.005),
        "Course": _codes(rng, n, COURSES, null_rate=0.005),
        "Daytime/evening attendance\t": _binary(rng, n, 0.89, null_rate=0.005),
        "Previous qualification": _codes(rng, n, PREVIOUS_QUALIFICATIONS, null_rate=0.005),
        "Previous qualification (grade)": _floats(rng, n, 133.0, 15.0, 0.0, 200.0, 0.015),
        "Nacionality": _codes(rng, n, NATIONALITIES, null_rate=0.005),
        "Mother's qualification": _codes(rng, n, QUALIFICATIONS, null_rate=0.01),
        "Father's qualification": _codes(rng, n, QUALIFICATIONS, null_rate=0.01),
        "Mother's occupation": _codes(rng, n, OCCUPATIONS, null_rate=0.02),
        "Father's occupation": _codes(rng, n, OCCUPATIONS, null_rate=0.02),
        "Admission grade": _floats(rng, n, 131.0, 14.0, 0.0, 200.0, 0.02),
        "Displaced": _binary(rng, n, 0.55, null_rate=0.005),
        "Educational special needs": _binary(rng, n, 0.012, null_rate=0.005),
        "Debtor": debtor,
        "Tuition fees up to date": tuition,
        "Gender": gender,
        "Scholarship holder": scholarship,
        "Age at enrollment": pd.array(age, dtype="Int64"),
        "International": _binary(rng, n, 0.025, null_rate=0.005),
        "Curricular units 1st sem (credited)": sem1["credited"],
        "Curricular units 1st sem (enrolled)": sem1["enrolled"],
        "Curricular units 1st sem (evaluations)": sem1["evaluations"],
        "Curricular units 1st sem (approved)": sem1["approved"],
        "Curricular units 1st sem (grade)": sem1["grade"],
        "Curricular units 1st sem (without evaluations)": sem1["without"],
        "Curricular units 2nd sem (credited)": sem2["credited"],
        "Curricular units 2nd sem (enrolled)": sem2["enrolled"],
        "Curricular units 2nd sem (evaluations)": sem2["evaluations"],
        "Curricular units 2nd sem (approved)": sem2["approved"],
        "Curricular units 2nd sem (grade)": sem2["grade"],
        "Curricular units 2nd sem (without evaluations)": sem2["without"],
        "Unemployment rate": unemployment,
        "Inflation rate": inflation,
        "GDP": gdp,
        "Target": target,
    }
    df = pd.DataFrame(data)
    inject_garbage(rng, df)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def inject_garbage(rng: np.random.Generator, df: pd.DataFrame, rows: int = 12) -> None:
    """Add a handful of impossible values so mark_garbage_as_nan() is exercised."""
    idx = rng.choice(df.index, size=rows, replace=False)
    df.loc[idx[0], "Marital status"] = 9
    df.loc[idx[1], "Marital status"] = 0
    df.loc[idx[2], "Admission grade"] = 250.0
    df.loc[idx[3], "Previous qualification (grade)"] = -50.0
    df.loc[idx[4], "Age at enrollment"] = 999
    df.loc[idx[5], "Gender"] = 2
    df.loc[idx[6], "Curricular units 1st sem (enrolled)"] = -3
    df.loc[idx[7], "Curricular units 2nd sem (grade)"] = 25.0
    df.loc[idx[8], "Curricular units 1st sem (evaluations)"] = -1
    df.loc[idx[9], "Curricular units 2nd sem (approved)"] = 40
    df.loc[idx[10], "Tuition fees up to date"] = 5
    df.loc[idx[11], "Course"] = 123456


def main() -> int:
    parser = argparse.ArgumentParser(description="Create synthetic CSVs with the project schema.")
    parser.add_argument(
        "--out",
        default="data/raw",
        help="output directory (default: data/raw, resolved from the project root)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing train.csv")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    out = (ROOT / args.out).resolve()
    train_path = out / "train.csv"

    if train_path.exists() and not args.force:
        print(f"Refusing to overwrite {train_path}.")
        print("This looks like real data. Pass --force only when you intentionally want")
        print("synthetic data in that folder (CI does this in a throwaway checkout).")
        return 2

    out.mkdir(parents=True, exist_ok=True)
    df = build_frame(args.seed)

    # Stratified split so train.csv has the exact real class counts.
    split_rng = np.random.default_rng(args.seed + 1)
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for label, n_train in CLASS_COUNTS.items():
        indices = df.index[df["Target"] == label].to_numpy(copy=True)
        split_rng.shuffle(indices)
        train_parts.append(indices[:n_train])
        test_parts.append(indices[n_train:])

    train_indices = np.concatenate(train_parts)
    test_indices = np.concatenate(test_parts)
    split_rng.shuffle(train_indices)
    split_rng.shuffle(test_indices)
    train = df.loc[train_indices].reset_index(drop=True)
    test = df.loc[test_indices].reset_index(drop=True)

    train.to_csv(train_path, index=False)
    test.drop(columns=["Target"]).to_csv(out / "test.csv", index=False)
    pd.DataFrame({"id": test["id"], "Target": "Graduate"}).to_csv(
        out / "sample_submission.csv", index=False
    )

    print(f"SYNTHETIC data written to {out}")
    print(f"  train.csv: {len(train)} rows | test.csv: {len(test)} rows")
    print(f"  target: {train['Target'].value_counts().to_dict()}")
    print("  Use for CI/smoke tests only - never for reported metrics or submissions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
