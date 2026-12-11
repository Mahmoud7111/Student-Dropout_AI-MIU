"""Repository hygiene checks (stdlib only).

Verifies that forbidden artifacts are not tracked, the raw data stays git-ignored,
no oversized files are committed, required project files exist, and Python sources
do not contain absolute local paths.

Usage (from the project root):

    python scripts/check_repo.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_BYTES = 5 * 1024 * 1024

# (pattern, reason) applied to tracked POSIX-style paths.
FORBIDDEN_TRACKED = [
    (re.compile(r"^data/raw/(?!\.gitkeep$)"), "raw datasets must never be committed"),
    (re.compile(r"\.joblib$"), "fitted models/masks must never be committed"),
    (re.compile(r"(^|/)\.ipynb_checkpoints/"), "notebook checkpoints must never be committed"),
    (re.compile(r"(^|/)__pycache__/"), "Python caches must never be committed"),
    (re.compile(r"^outputs/models/(?!\.gitkeep$)"), "outputs/models is git-ignored"),
    (re.compile(r"(^|/)\.venv/"), "the virtual environment must never be committed"),
]

REQUIRED_PATHS = [
    "README.md",
    "PROJECT_GUIDE.md",
    "TEAM_SPLIT.md",
    "AGENTS.md",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "setup_check.py",
    ".gitignore",
    ".github/workflows/ci.yml",
    "notebooks/01_phase1_eda_preprocessing.ipynb",
    "notebooks/02_phase2_ga_models_kaggle.ipynb",
    "scripts/check_repo.py",
    "scripts/check_notebooks.py",
    "scripts/make_fixture.py",
    "scripts/check_submission.py",
    "data/raw/.gitkeep",
]

IGNORE_PROBES = [
    "data/raw/train.csv",
    "outputs/models/preprocessor.joblib",
    ".venv/pyvenv.cfg",
]

# Absolute home paths (Windows user folders and Unix home directories).
ABSOLUTE_HOME_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/](?:users|documents and settings)[\\/]|/(?:users|home)/[\w.-]+/)"
)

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


def git(*args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None


def check_required_paths() -> None:
    print("Required files")
    for rel in REQUIRED_PATHS:
        if (ROOT / rel).exists():
            ok(rel)
        else:
            fail(f"missing required file: {rel}")


def check_gitignore() -> None:
    print("Ignore rules")
    for probe in IGNORE_PROBES:
        result = git("check-ignore", "-q", probe)
        if result is None:
            warn("git not available; skipping ignore-rule checks")
            return
        if result.returncode == 0:
            ok(f"{probe} is git-ignored")
        else:
            fail(f"{probe} is NOT git-ignored")


def check_tracked_files() -> None:
    print("Tracked files")
    result = git("ls-files", "-z")
    if result is None or result.returncode != 0:
        warn("git not available; skipping tracked-file checks")
        return

    tracked = [p for p in result.stdout.split("\0") if p]
    problems = 0
    for path in tracked:
        posix = path.replace("\\", "/")
        for pattern, reason in FORBIDDEN_TRACKED:
            if pattern.search(posix):
                fail(f"forbidden tracked file: {path} ({reason})")
                problems += 1
                break
        full = ROOT / path
        if full.is_file() and full.stat().st_size > MAX_TRACKED_BYTES:
            size_mb = full.stat().st_size / (1024 * 1024)
            fail(f"tracked file larger than 5 MB: {path} ({size_mb:.1f} MB)")
            problems += 1
    if problems == 0:
        ok(f"{len(tracked)} tracked files, no forbidden artifacts or oversized files")


def check_absolute_paths() -> None:
    print("Absolute local paths")
    candidates = [ROOT / "setup_check.py"]
    candidates += sorted((ROOT / "scripts").glob("*.py"))
    pipeline = ROOT / "pipeline.py"
    if pipeline.exists():
        candidates.append(pipeline)

    problems = 0
    for path in candidates:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in ABSOLUTE_HOME_RE.finditer(text):
            fail(f"absolute local path in {path.relative_to(ROOT)}: {match.group(0)}")
            problems += 1
    if problems == 0:
        ok(f"{len(candidates)} Python files contain no absolute home paths")


def main() -> int:
    print(f"Project root: {ROOT}\n")
    check_required_paths()
    check_gitignore()
    check_tracked_files()
    check_absolute_paths()

    print()
    if failures:
        print(f"REPO CHECKS FAILED: {len(failures)} problem(s).")
        return 1
    if warnings:
        print(f"REPO CHECKS OK with {len(warnings)} warning(s).")
    else:
        print("REPO CHECKS OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
