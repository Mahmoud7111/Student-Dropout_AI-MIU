"""Setup check for the Student Dropout project.

Verifies the Python version, installed packages, raw data files and folder layout.
It does not run any project code and writes nothing.

Usage (from the project root, with the virtual environment active):

    python setup_check.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MIN_PYTHON = (3, 10)
PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "imbalanced-learn": "imblearn",
    "deap": "deap",
    "joblib": "joblib",
    "jupyter": "jupyter",
}

DATA_FILES = ["train.csv", "test.csv", "sample_submission.csv"]
FOLDERS = [
    "data/raw",
    "notebooks",
    "outputs/figures",
    "outputs/models",
    "outputs/results",
    "outputs/submissions",
    "report/figures",
]

# Expected columns after stripping header whitespace (see load_raw in the notebooks).
BINARY = [
    "Gender",
    "International",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "Daytime/evening attendance",
]
CATEGORICAL_CODES = [
    "Marital status",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Application mode",
    "Course",
    "Previous qualification",
]
NUMERIC = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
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
FEATURES = CATEGORICAL_CODES + BINARY + NUMERIC
EXPECTED_CLASSES = {"Graduate", "Dropout", "Enrolled"}

failures: list[str] = []


def ok(message: str) -> None:
    print(f"  OK   {message}")


def fail(message: str) -> None:
    failures.append(message)
    print(f"  FAIL {message}")


def check_python() -> None:
    print("Python")
    version = sys.version_info
    if version >= MIN_PYTHON:
        ok(f"{version.major}.{version.minor}.{version.micro} ({sys.executable})")
    else:
        fail(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required, found {version.major}.{version.minor}")


def check_packages() -> None:
    print("\nPackages")
    for label, module in PACKAGES.items():
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if found:
            ok(label)
        else:
            fail(f"{label} is not installed (pip install -r requirements.txt)")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        rows = [dict(zip(header, row)) for row in reader]
    return header, rows


def check_folders() -> None:
    print("\nFolders")
    for folder in FOLDERS:
        path = ROOT / folder
        if path.is_dir():
            ok(folder)
        else:
            fail(f"missing folder: {folder}")


def check_data(data_dir: Path) -> None:
    print("\nData")
    missing = [name for name in DATA_FILES if not (data_dir / name).is_file()]
    if missing:
        for name in missing:
            fail(f"missing file: {data_dir / name}")
        return

    train_header, train_rows = read_csv(data_dir / "train.csv")
    test_header, test_rows = read_csv(data_dir / "test.csv")
    sample_header, sample_rows = read_csv(data_dir / "sample_submission.csv")

    if len(train_rows) == 3539 and len(train_header) == 38:
        ok(f"train.csv: {len(train_rows)} rows x {len(train_header)} columns")
    else:
        fail(f"train.csv: expected 3539 x 38, found {len(train_rows)} x {len(train_header)}")

    if len(test_rows) == 885 and len(test_header) == 37:
        ok(f"test.csv: {len(test_rows)} rows x {len(test_header)} columns")
    else:
        fail(f"test.csv: expected 885 x 37, found {len(test_rows)} x {len(test_header)}")

    if sample_header == ["id", "Target"] and len(sample_rows) == 885:
        ok("sample_submission.csv: 885 rows, columns [id, Target]")
    else:
        fail("sample_submission.csv: expected 885 rows with columns [id, Target]")

    expected_train = {"id", *FEATURES, "Target"}
    if len(train_header) == len(expected_train) and set(train_header) == expected_train:
        ok("train.csv headers match the column dictionary (after stripping whitespace)")
    else:
        unexpected = sorted(c for c in train_header if c not in expected_train)
        absent = sorted(c for c in expected_train if c not in train_header)
        fail(f"train.csv headers differ (unexpected={unexpected}, missing={absent})")

    expected_test = {"id", *FEATURES}
    if len(test_header) == len(expected_test) and set(test_header) == expected_test:
        ok("test.csv headers match (Target absent, as expected)")
    else:
        fail("test.csv headers differ from the train features")

    targets = {row.get("Target", "") for row in train_rows}
    if targets == EXPECTED_CLASSES:
        counts = {c: sum(1 for r in train_rows if r.get("Target") == c) for c in sorted(EXPECTED_CLASSES)}
        ok(f"Target classes: {counts}")
    else:
        fail(f"unexpected Target values: {sorted(targets)}")

    train_ids = [row["id"] for row in train_rows]
    test_ids = [row["id"] for row in test_rows]
    sample_ids = [row["id"] for row in sample_rows]
    if len(set(train_ids)) == len(train_ids) and len(set(test_ids)) == len(test_ids):
        ok("ids are unique in train and test")
    else:
        fail("duplicate ids found")
    if test_ids == sample_ids:
        ok("test.csv and sample_submission.csv ids are in the same order")
    else:
        fail("test.csv and sample_submission.csv ids are not aligned")

    if train_header and train_header[0] == "id" and train_header[-1] == "Target":
        ok("id is first and Target is last (expected layout)")
    else:
        fail(f"unexpected column order: first={train_header[:1]}, last={train_header[-1:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the project environment, data and folders.")
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="directory containing train.csv/test.csv/sample_submission.csv (default: data/raw)",
    )
    args = parser.parse_args()
    data_dir = (ROOT / args.data_dir).resolve()

    print(f"Project root: {ROOT}")
    print(f"Data directory: {data_dir}\n")
    check_python()
    check_packages()
    check_folders()
    check_data(data_dir)

    print()
    if failures:
        print(f"SETUP INCOMPLETE: {len(failures)} check(s) failed.")
        return 1
    print("SETUP OK: environment, data and folders are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
