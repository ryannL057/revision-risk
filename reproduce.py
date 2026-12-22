"""Recompute the paper's results from the scores in data/. No model or GPU is needed.

    python reproduce.py           the main comparison, in about a second
    python reproduce.py --full    Tables 4 to 7 and Figures 1 to 3, in about 15 seconds
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from analysis import report, results
from analysis.cohorts import COHORTS

ROOT = Path(__file__).resolve().parent

# The paper counts 79 Huginn questions whose choices all have the same number of tokens. The
# original check compared lengths recovered from float32 scores, and rounding hid 22 of them.
CORRECTED, CORRECT_COUNT = "huginn / fixed winners / equal token counts", 101


def compare(found, paper, path=()):
    """Yield every entry in the paper's results as its name, size and count of mismatches."""
    if isinstance(paper, dict):
        for key in paper:
            yield from compare(found[key], paper[key], (*path, key))
    else:
        found, paper = np.asarray(found, dtype=float), np.asarray(paper, dtype=float)
        if found.shape != paper.shape:
            raise ValueError(f"{' / '.join(path)}: shape {found.shape}, paper {paper.shape}")
        agree = np.abs(found - paper) < 0.005  # false for NaN as well
        yield " / ".join(path), paper.size, int(np.sum(~agree))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="write tables and figures to output/")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.full:
        print(report.main_comparison())
        return

    found = {key: results.compute(cohort) for key, cohort in COHORTS.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(found, indent=1) + "\n")
    (args.output / "tables.md").write_text(report.markdown(found))
    os.environ["MPLBACKEND"] = "agg"  # figures only go to files
    from analysis import figures
    figures.draw(found, args.output)
    print(f"Wrote tables.md, results.json and the figures to {args.output}")

    paper = json.loads((ROOT / "paper" / "results.json").read_text())
    entries = list(compare(found, paper))
    different = [name for name, _, missed in entries if missed]
    total, missed = (sum(entry[i] for entry in entries) for i in (1, 2))
    print(f"{total - missed} of {total} numbers match the paper's results to two decimals.")
    for name in different:
        print(f"Different: {name}")
    count = found["huginn"]["fixed winners"]["equal token counts"]
    if different != [CORRECTED] or count != CORRECT_COUNT:
        sys.exit("Expected only the count corrected in paper/errata.md to differ.")
    print(f"The paper has 79 there. The correct count is {count}, see paper/errata.md.")


if __name__ == "__main__":
    main()
