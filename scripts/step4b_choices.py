"""
Diagnostic 4b: do the rebuild's own choices explain why small groups solve too easily?

Three variants of step 4's small-group attempts, each changing one choice the
paper's text leaves open (plan and rule in the lab notebook, M-0030):

1. "uniform switch": the switching ant is picked uniformly, not by its rate;
2. "lifter faces out": a new lifter turns to face straight out from the load;
3. "start at the back": the load starts against the first chamber's back wall.

Rule for each variant (fixed before the runs): "explains" if every checkpoint
of both small conditions is within 15 points of the paper's Fig. S4a value;
"explains part" if every checkpoint moves toward the paper's value by at least
half of step 4's gap; otherwise "does not explain".

Usage
-----
    .venv/bin/python scripts/step4b_choices.py STEP4_DIR OUT_DIR [--runs 100] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from step4_puzzle import CHECKPOINTS, CONDITIONS, PAPER, TOLERANCE, attempt

from piano_movers.states import STATES

SMALL_CONDITIONS = ("small, no skirt", "small, with skirt")
VARIANTS = ("uniform switch", "lifter faces out", "start at the back")


def run_variant(variant: str, condition: str, seed: int) -> tuple[str, dict[str, object]]:
    """Run one small-group attempt under one variant."""
    board, load, _, _ = CONDITIONS[condition]
    if variant == "uniform switch":
        return variant, attempt(condition, seed, options={"switch_pick": "uniform"})
    if variant == "lifter faces out":
        return variant, attempt(condition, seed, options={"lifter_faces_out": True})
    back = load.length / 2 + load.centroid_offset() + 0.05
    return variant, attempt(condition, seed, start=(back, board.breadth / 2, 0.0))


def main() -> int:
    """Run every variant, apply the rule to each, and write results.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step4", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    step4 = json.loads((args.step4 / "results.json").read_text())["conditions"]
    begun = time.time()
    jobs = [(v, c, seed) for v in VARIANTS for c in SMALL_CONDITIONS for seed in range(1, args.runs + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(run_variant, *zip(*jobs, strict=True)))
    report: dict[str, object] = {}
    for variant in VARIANTS:
        rows = []
        for condition in SMALL_CONDITIONS:
            mine = [o for v, o in outcomes if v == variant and o["condition"] == condition]
            solved_at = np.array([float(o["path_dcor"]) if o["solved"] else math.inf for o in mine])  # type: ignore[arg-type]
            for c, paper in zip(CHECKPOINTS, PAPER[condition], strict=True):
                before = float(step4[condition]["percent_solved_within"][str(c)])
                now = float(100 * (solved_at <= c).mean())
                gap = before - paper
                rows.append({"condition": condition, "path_dcor": c, "paper": paper, "step4": before, "now": now,
                             "within_15": abs(now - paper) <= TOLERANCE,
                             "share_of_gap_closed": (before - now) / gap if gap else 1.0})
        explains = all(r["within_15"] for r in rows)
        part = all(float(r["share_of_gap_closed"]) >= 0.5 for r in rows)  # type: ignore[arg-type]
        report[variant] = {
            "verdict": "explains" if explains else ("explains part" if part else "does not explain"),
            "checkpoints": rows,
            "entered_b": {c: int(sum(bool((np.asarray(o["states"]) == STATES.index("b")).any())
                                     for v, o in outcomes if v == variant and o["condition"] == c))
                          for c in SMALL_CONDITIONS}}
    result = {"seconds": round(time.time() - begun, 1), "variants": report}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
