"""
Step 4 rerun with the damping calibrated against Fig. S8 (plan in the lab notebook, M-0036).

Reads the chosen linear and angular factors from the calibration's results.json
and reruns step 4's 400 attempts (four conditions, seeds 1 to 100) with the
damping per carrier divided by them. Rule, as in step 4 (M-0024): all 16
checkpoints within 15 points of the paper's Fig. S4a values.

Usage
-----
    .venv/bin/python scripts/step4e_rerun.py CALIBRATION_DIR [--runs 100] [--workers 12]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from step4_puzzle import CHECKPOINTS, CONDITIONS, PAPER, TOLERANCE, attempt


def calibrated_attempt(linear: float, angular: float, condition: str, seed: int) -> dict[str, object]:
    """Run one step 4 attempt with the calibrated damping."""
    base = CONDITIONS[condition][2]
    params = dataclasses.replace(base, gamma_lin=base.gamma_lin / linear, gamma_rot=base.gamma_rot / angular)
    return attempt(condition, seed, params=params)


def main() -> int:
    """Rerun step 4 with the calibrated damping, apply its rule, and write rerun.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    chosen = json.loads((args.out / "results.json").read_text())["chosen"]
    linear, angular = float(chosen["linear_factor"]), float(chosen["angular_factor"])
    begun = time.time()
    jobs = [(linear, angular, c, seed) for c in CONDITIONS for seed in range(1, args.runs + 1)]
    jobs.sort(key=lambda j: j[2].startswith("small"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(calibrated_attempt, *zip(*jobs, strict=True)))
    rows, speeds = [], {}
    for condition in CONDITIONS:
        mine = [o for o in outcomes if o["condition"] == condition]
        solved_at = np.array([float(o["path_dcor"]) if o["solved"] else math.inf for o in mine])  # type: ignore[arg-type]
        pooled = np.vstack([np.asarray(o["samples"]) for o in mine])
        speeds[condition] = {"mean_speed_cm_per_s": float(np.hypot(pooled[:, 4], pooled[:, 5]).mean()),
                             "turning_sd_rad_per_s": float(pooled[:, 6].std()),
                             "solved": int(sum(bool(o["solved"]) for o in mine))}
        for c, paper in zip(CHECKPOINTS, PAPER[condition], strict=True):
            now = float(100 * (solved_at <= c).mean())
            rows.append({"condition": condition, "path_dcor": c, "paper": paper, "now": now,
                         "within_15": abs(now - paper) <= TOLERANCE})
    result = {"seconds": round(time.time() - begun, 1), "linear_factor": linear, "angular_factor": angular,
              "checkpoints": rows, "motion": speeds, "passes": all(r["within_15"] for r in rows)}
    (args.out / "rerun.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
