"""Notebook structure and script-safety checks (stdlib only).

Checks every notebook in notebooks/ for:
  * valid JSON / nbformat structure
  * no magics, shell commands, get_ipython() or display()
  * no committed error outputs and ordered execution counts
  * required config cell contents
  * the Phase 1/Phase 2 hand-off contract once the notebook has real code

Usage (from the project root):

    python scripts/check_notebooks.py
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ABSOLUTE_HOME_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/](?:users|documents and settings)[\\/]|/(?:users|home)/[\w.-]+/)"
)

MAGIC_LINE_RE = re.compile(r"^\s*[%!]")
DISPLAY_RE = re.compile(r"(^|[^\w.])display\s*\(")

NOTEBOOKS = {
    "notebooks/01_phase1_eda_preprocessing.ipynb": {
        "label": "Phase 1",
        "must_contain": [
            (r"RANDOM_STATE\s*=\s*42", "RANDOM_STATE = 42"),
            (r"def\s+load_raw\s*\(", "load_raw() loader"),
            (r"os\.chdir\s*\(", "os.chdir(ROOT)"),
        ],
        "contract": [
            (r"\bXtr\b", "Xtr"),
            (r"\bXva\b", "Xva"),
            (r"\bXte\b", "Xte"),
            (r"\bytr\b", "ytr"),
            (r"\byva\b", "yva"),
            (r"\byte\b", "yte"),
            (r"\bpre\b", "pre"),
            (r"\ble\b", "le"),
            (r"\bfeature_names\b", "feature_names"),
        ],
        "min_code_cells": 4,
    },
    "notebooks/02_phase2_ga_models_kaggle.ipynb": {
        "label": "Phase 2",
        "must_contain": [
            (r"RANDOM_STATE\s*=\s*42", "RANDOM_STATE = 42"),
            (r"os\.chdir\s*\(", "os.chdir(ROOT)"),
        ],
        "contract": [
            (r"\bmask\b", "GA mask"),
            (r"\bga_mask\b", "ga_mask artifact"),
            (r"\bbest_model\b", "best_model"),
        ],
        "min_code_cells": 4,
    },
}

failures: list[str] = []
warnings: list[str] = []


def ok(message: str) -> None:
    print(f"  OK   {message}")


def fail(message: str) -> None:
    failures.append(message)
    print(f"  FAIL {message}")


def warn(message: str) -> None:
    warnings.append(message)
    print(f"  WARN {message}")


def code_source(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def check_cell_safety(label: str, index: int, source: str) -> None:
    for lineno, line in enumerate(source.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if MAGIC_LINE_RE.match(line):
            fail(f"{label}: cell {index + 1} line {lineno} uses a magic/shell command: {stripped}")
        if "get_ipython(" in stripped:
            fail(f"{label}: cell {index + 1} line {lineno} uses get_ipython()")
        if DISPLAY_RE.search(stripped):
            fail(f"{label}: cell {index + 1} line {lineno} uses display(); use print() instead")
        match = ABSOLUTE_HOME_RE.search(stripped)
        if match:
            fail(
                f"{label}: cell {index + 1} line {lineno} contains an absolute local path: "
                f"{match.group(0)}"
            )


def check_outputs(label: str, cells: list[dict]) -> None:
    counts: list[int] = []
    for index, cell in enumerate(cells):
        outputs = cell.get("outputs") or []
        for output in outputs:
            if output.get("output_type") == "error":
                fail(f"{label}: cell {index + 1} contains an error output (re-run before committing)")
        if outputs:
            count = cell.get("execution_count")
            if count is None:
                fail(f"{label}: cell {index + 1} has outputs but no execution_count")
            else:
                counts.append(count)
    if counts != sorted(counts) or len(counts) != len(set(counts)):
        fail(f"{label}: execution counts are not strictly increasing: {counts}")
    else:
        ok(f"execution counts ordered ({len(counts)} executed cell(s))")


def check_notebook(rel_path: str, spec: dict) -> None:
    print(f"\n{rel_path}")
    path = ROOT / rel_path
    label = spec["label"]
    if not path.is_file():
        fail(f"{label}: notebook not found")
        return

    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"{label}: invalid JSON ({exc})")
        return
    ok(f"valid JSON (nbformat {nb.get('nbformat')}.{nb.get('nbformat_minor')})")

    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        fail(f"{label}: notebook has no cells")
        return

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    if not code_cells:
        fail(f"{label}: notebook has no code cells")
        return

    sources = [code_source(c) for c in code_cells]
    joined = "\n".join(sources)
    non_empty = sum(1 for s in sources if s.strip())

    for index, source in enumerate(sources):
        check_cell_safety(label, index, source)
        if source.strip():
            try:
                ast.parse(source)
            except SyntaxError as exc:
                fail(f"{label}: cell {index + 1} has a syntax error: {exc}")

    first = sources[0]
    missing = [name for pattern, name in spec["must_contain"] if not re.search(pattern, first)]
    if missing:
        fail(f"{label}: first code cell is missing config: {', '.join(missing)}")
    else:
        ok("first code cell contains the required config")

    if non_empty < spec["min_code_cells"]:
        warn(
            f"{label}: skeleton only ({non_empty} non-empty code cell(s)); "
            "hand-off contract check skipped until the phase code is added"
        )
    else:
        missing = [name for pattern, name in spec["contract"] if not re.search(pattern, joined)]
        if missing:
            fail(f"{label}: hand-off contract missing: {', '.join(missing)}")
        else:
            ok("hand-off contract names present")

    check_outputs(label, code_cells)


def main() -> int:
    print(f"Project root: {ROOT}")
    for rel_path, spec in NOTEBOOKS.items():
        check_notebook(rel_path, spec)

    print()
    if failures:
        print(f"NOTEBOOK CHECKS FAILED: {len(failures)} problem(s).")
        return 1
    if warnings:
        print(f"NOTEBOOK CHECKS OK with {len(warnings)} warning(s).")
    else:
        print("NOTEBOOK CHECKS OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
