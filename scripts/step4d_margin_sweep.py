"""
Diagnostic 4d: a sweep of Box2D's collision margin on the small puzzle.

Box2D's skin is 0.01 physics units; the number of physics units per centimetre
sets its size. Step 4 used 10 (skin 0.01 mm) and diagnostic 4a used 1 (0.1 mm).
This runs 5, 3, 2 and 1.5 (skins 0.02, 0.033, 0.05, 0.067 mm) on the small
group's 200 attempts (plan and rule in the lab notebook, M-0032).

Rule (fixed before the run): a setting "is consistent with the paper" if all 8
small-group checkpoints (both loads, 100 to 400 widths) are within 15 points
of the paper's Fig. S4a values at that one setting. Settings 10 and 1 come
from steps 4 and 4a.

Usage
-----
    .venv/bin/python scripts/step4d_margin_sweep.py STEP4_DIR STEP4A_DIR OUT_DIR [--runs 100] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from step4_puzzle import CHECKPOINTS, PAPER, TOLERANCE, attempt

SMALL_CONDITIONS = ("small, no skirt", "small, with skirt")
SCALES = (5.0, 3.0, 2.0, 1.5)


def scaled_attempt(scale: float, condition: str, seed: int) -> tuple[float, dict[str, object]]:
    """Run one small-group attempt with the physics engine at a given number of units per centimetre."""
    return scale, attempt(condition, seed, options={"scale": scale})


def main() -> int:
    """Run the sweep, add steps 4 and 4a as the end points, apply the rule, and write results.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step4", type=Path)
    parser.add_argument("step4a", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    jobs = [(s, c, seed) for s in SCALES for c in SMALL_CONDITIONS for seed in range(1, args.runs + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(scaled_attempt, *zip(*jobs, strict=True)))
    curves: dict[str, dict[str, list[float]]] = {}
    step4 = json.loads((args.step4 / "results.json").read_text())["conditions"]
    curves["10"] = {c: [float(step4[c]["percent_solved_within"][str(k)]) for k in CHECKPOINTS]
                    for c in SMALL_CONDITIONS}
    step4a = json.loads((args.step4a / "results.json").read_text())["checkpoints"]
    curves["1"] = {c: [float(r["now_cm"]) for r in step4a if r["condition"] == c] for c in SMALL_CONDITIONS}
    for scale in SCALES:
        curves[f"{scale:g}"] = {}
        for condition in SMALL_CONDITIONS:
            mine = [o for s, o in outcomes if s == scale and o["condition"] == condition]
            solved_at = np.array([float(o["path_dcor"]) if o["solved"] else math.inf for o in mine])  # type: ignore[arg-type]
            curves[f"{scale:g}"][condition] = [float(100 * (solved_at <= k).mean()) for k in CHECKPOINTS]
    verdicts = {}
    for key, by_condition in curves.items():
        verdicts[key] = all(abs(by_condition[c][i] - PAPER[c][i]) <= TOLERANCE
                            for c in SMALL_CONDITIONS for i in range(len(CHECKPOINTS)))
    result = {"seconds": round(time.time() - begun, 1), "skin_mm": {k: 0.1 / float(k) for k in curves},
              "curves_percent_solved_within_100_200_300_400": curves,
              "paper": {c: PAPER[c] for c in SMALL_CONDITIONS},
              "consistent_with_paper": verdicts, "any_consistent": any(verdicts.values())}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
