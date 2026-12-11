"""Validate the newest Kaggle submission file (stdlib only).

Checks the newest outputs/submissions/submission_*.csv against the fixture/reference
sample_submission.csv: exact columns, row count, id order and allowed string labels.

Usage (from the project root):

    python scripts/check_submission.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_LABELS = {"Graduate", "Dropout", "Enrolled"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the newest submission CSV.")
    parser.add_argument("--submissions-dir", default="outputs/submissions")
    parser.add_argument("--sample", default="data/raw/sample_submission.csv")
    args = parser.parse_args()

    submissions_dir = (ROOT / args.submissions_dir).resolve()
    sample_path = (ROOT / args.sample).resolve()

    failures = 0
    if not sample_path.is_file():
        print(f"FAIL reference sample not found: {sample_path}")
        return 1

    candidates = sorted(
        submissions_dir.glob("submission_*.csv"),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        print(f"FAIL no submission_*.csv found in {submissions_dir}")
        return 1

    submission = candidates[-1]
    print(f"Checking {submission}")

    with submission.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = [c.strip() for c in next(reader)]
        rows = list(reader)

    if header != ["id", "Target"]:
        print(f"FAIL header must be ['id', 'Target'], found {header}")
        failures += 1
    else:
        print("  OK   header is ['id', 'Target']")

    sample = read_rows(sample_path)
    sample_ids = [row["id"].strip() for row in sample]

    if len(rows) != len(sample_ids):
        print(f"FAIL expected {len(sample_ids)} rows, found {len(rows)}")
        failures += 1
    else:
        print(f"  OK   {len(rows)} rows")

    if any(len(row) != 2 for row in rows):
        print("FAIL every data row must contain exactly two fields (id, Target)")
        failures += 1
        rows = [row for row in rows if len(row) == 2]

    if len(rows) == len(sample_ids):
        row_ids = [row[0].strip() for row in rows]
        if row_ids == sample_ids:
            print("  OK   ids align with the reference sample")
        else:
            print("FAIL ids do not match the reference sample/order")
            failures += 1
        if len(set(row_ids)) != len(row_ids):
            print("FAIL duplicate ids found")
            failures += 1

        labels = [row[1].strip() for row in rows]
        bad = sorted({label for label in labels if label not in ALLOWED_LABELS})
        if bad:
            print(f"FAIL invalid labels: {bad}")
            failures += 1
        elif any(label == "" for label in labels):
            print("FAIL empty labels found")
            failures += 1
        else:
            counts = {label: labels.count(label) for label in sorted(ALLOWED_LABELS)}
            print(f"  OK   string labels only: {counts}")

    print()
    if failures:
        print(f"SUBMISSION CHECK FAILED: {failures} problem(s).")
        return 1
    print("SUBMISSION CHECK OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
