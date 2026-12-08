"""
Diagnostic 4c: step 4's attempts with path length summed at every physics step.

The motion is identical to step 4 (checked attempt by attempt against step 4's
stored record); only the path is also measured at every physics step instead
of over samples 0.1 s apart (plan and rule in the lab notebook, M-0032).

Rule (fixed before the run): "explains" if all 16 checkpoints are within 15
points of the paper's Fig. S4a values; "explains part" if every small-group
checkpoint moves toward the paper by at least half of step 4's gap; otherwise
"does not explain".

Usage
-----
    .venv/bin/python scripts/step4c_fine_path.py STEP4_DIR OUT_DIR [--runs 100] [--workers 8]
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


def fine_attempt(condition: str, seed: int) -> dict[str, object]:
    """Re-run one step 4 attempt, keeping the path summed at every physics step."""
    return attempt(condition, seed, options={"fine_path_r_av": CONDITIONS[condition][3]})


def main() -> int:
    """Re-run every step 4 attempt, check the motion matches, apply the rule, and write results.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step4", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stored = np.load(args.step4 / "attempts.npz")
    step4 = json.loads((args.step4 / "results.json").read_text())["conditions"]
    begun = time.time()
    jobs = [(c, seed) for c in CONDITIONS for seed in range(1, args.runs + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(fine_attempt, *zip(*jobs, strict=True)))
    mismatched = [f"{o['condition']}|{o['seed']}" for o in outcomes
                  if not np.array_equal(np.asarray(o["samples"]), stored[f"{o['condition']}|{o['seed']}|samples"],
                                        equal_nan=True)]
    rows, ratios = [], {}
    for condition in CONDITIONS:
        mine = [o for o in outcomes if o["condition"] == condition]
        fine_at = np.array([float(o["fine_path_dcor"]) if o["solved"] else math.inf for o in mine])  # type: ignore[arg-type]
        coarse = np.array([float(o["path_dcor"]) for o in mine])  # type: ignore[arg-type]
        fine = np.array([float(o["fine_path_dcor"]) for o in mine])  # type: ignore[arg-type]
        ratios[condition] = {"median_fine_over_sampled": float(np.median(fine / coarse)),
                             "min": float((fine / coarse).min()), "max": float((fine / coarse).max())}
        for c, paper in zip(CHECKPOINTS, PAPER[condition], strict=True):
            before = float(step4[condition]["percent_solved_within"][str(c)])
            now = float(100 * (fine_at <= c).mean())
            gap = before - paper
            rows.append({"condition": condition, "path_dcor": c, "paper": paper, "step4": before, "now": now,
                         "within_15": abs(now - paper) <= TOLERANCE,
                         "share_of_gap_closed": (before - now) / gap if gap else 1.0})
    small = [r for r in rows if str(r["condition"]).startswith("small")]
    explains = all(r["within_15"] for r in rows)
    part = all(float(r["share_of_gap_closed"]) >= 0.5 for r in small)  # type: ignore[arg-type]
    result = {"seconds": round(time.time() - begun, 1), "motion_mismatches": mismatched,
              "verdict": "explains" if explains else ("explains part" if part else "does not explain"),
              "fine_over_sampled_path": ratios, "checkpoints": rows}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
