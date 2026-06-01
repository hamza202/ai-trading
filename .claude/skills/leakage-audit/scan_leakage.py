#!/usr/bin/env python3
"""Heuristic look-ahead / data-leakage scanner for the gold trading system.

This is a HEURISTIC AID, not a proof of correctness. It flags line-level
patterns that frequently indicate look-ahead bias or leakage. It has false
positives (e.g. a whole-series aggregate is fine in label code but a leak in
feature code) and cannot catch logical leaks. Read every finding and judge it
against the manual checklist and the freeze test in SKILL.md.

Usage:
    python scan_leakage.py <path>           # scan a dir or file
    python scan_leakage.py src/features      # example

Exit code is non-zero when findings exist, so it can be used as a pre-commit hook.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# (compiled regex, short tag, explanation)
RULES = [
    (re.compile(r"\.shift\(\s*-"),
     "negative-shift",
     "shift(-k) pulls FUTURE values into the present. Features may only shift with non-negative lag."),
    (re.compile(r"center\s*=\s*True"),
     "centered-window",
     "Centered rolling window includes future bars. Use trailing windows (center=False)."),
    (re.compile(r"(?:method\s*=\s*['\"]bfill['\"]|method\s*=\s*['\"]backfill['\"]|\.bfill\(|\.backfill\()"),
     "backfill",
     "Backward fill propagates FUTURE values backward — look-ahead."),
    (re.compile(r"(?:\.iloc\[\s*[A-Za-z_]\w*\s*\+|\[\s*i\s*\+\s*\d|\[\s*idx\s*\+)"),
     "forward-index",
     "Forward indexing (i+1, idx+n). Verify this is LABEL logic, not feature logic."),
    (re.compile(r"(?:StandardScaler|MinMaxScaler|RobustScaler|QuantileTransformer|Normalizer)\s*\([^)]*\)\s*\.fit\("),
     "scaler-fit",
     "Scaler fit outside a CV-aware Pipeline can leak test statistics into training. Fit on the training fold only."),
    (re.compile(r"\b(?:df|data|prices|ohlc)\b\s*\[[^\]]+\]\s*\.\s*(?:max|min|mean|std|median|quantile|sum)\s*\("),
     "global-aggregate",
     "Whole-series aggregate. As a FEATURE this leaks global (future-inclusive) statistics. Use rolling()/expanding()."),
    (re.compile(r"train_test_split\s*\("),
     "naive-split",
     "train_test_split() shuffles by default and ignores temporal order + label overlap. Use a purged, embargoed, time-ordered split."),
    (re.compile(r"\b(?:KFold|StratifiedKFold|cross_val_score|cross_validate|GridSearchCV|RandomizedSearchCV)\s*\("),
     "naive-cv",
     "Standard CV assumes IID samples. Triple-barrier labels overlap -> use PurgedKFold + embargo."),
    (re.compile(r"\.rolling\([^)]*\)\.\w+\(\)\.shift\(\s*-"),
     "rolling-future",
     "Rolling stat shifted into the future — look-ahead."),
]

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".claude"}


def scan_file(path: Path) -> list[tuple[int, str, str, str]]:
    findings = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return findings
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for pattern, tag, msg in RULES:
            if pattern.search(line):
                findings.append((lineno, tag, msg, stripped[:120]))
    return findings


def iter_py_files(root: Path):
    if root.is_file():
        if root.suffix == ".py":
            yield root
        return
    for p in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        yield p


def main() -> int:
    ap = argparse.ArgumentParser(description="Heuristic leakage scanner.")
    ap.add_argument("path", help="File or directory to scan")
    args = ap.parse_args()

    root = Path(args.path)
    if not root.exists():
        print(f"error: path not found: {root}", file=sys.stderr)
        return 2

    total = 0
    for f in sorted(iter_py_files(root)):
        findings = scan_file(f)
        if not findings:
            continue
        print(f"\n{f}")
        for lineno, tag, msg, snippet in findings:
            total += 1
            print(f"  L{lineno} [{tag}] {msg}")
            print(f"        > {snippet}")

    print("\n" + "-" * 60)
    if total:
        print(f"{total} potential issue(s) flagged. Review each against the "
              f"manual checklist + freeze test in SKILL.md — these are heuristics, "
              f"not proof. Dismiss false positives with a written reason.")
        return 1
    print("No heuristic patterns flagged. NOTE: this does not prove the code is "
          "leak-free. Still run the manual checklist and the freeze test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
