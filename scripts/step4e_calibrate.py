"""
Calibration 4e: tune the damping per carrier against the paper's Fig. S8, as the authors did.

Nine settings (linear damping divided by 1.5, 2 or 3; angular by 1.5, 2.5 or
4), each run for 20 attempts of each size on the skirted loads (seeds 1001 to
1020) for up to 900 simulated seconds. The chosen setting minimises the sum of
squared log ratios between four measures and Fig. S4's simulation targets
(plan in the lab notebook, M-0036).

Usage
-----
    .venv/bin/python scripts/step4e_calibrate.py OUT_DIR [--workers 12]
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
from step4_puzzle import CONDITIONS, attempt

LINEAR = (1.5, 2.0, 3.0)
ANGULAR = (1.5, 2.5, 4.0)
SEEDS = range(1001, 1021)
TARGETS = {"small speed": 0.125, "large speed": 0.41, "small turning sd": 0.28, "large turning sd": 0.11}
STEP4 = {"small speed": 0.085, "large speed": 0.20, "small turning sd": 0.21, "large turning sd": 0.04}


def run(linear: float, angular: float, size: str, seed: int) -> tuple[float, float, str, np.ndarray]:
    """Run one skirted attempt with the damping divided by the given factors, for up to 900 s."""
    condition = f"{size}, with skirt"
    base = CONDITIONS[condition][2]
    params = dataclasses.replace(base, gamma_lin=base.gamma_lin / linear, gamma_rot=base.gamma_rot / angular)
    outcome = attempt(condition, seed, params=params, time_cap=900.0)
    return linear, angular, size, np.asarray(outcome["samples"])


def main() -> int:
    """Run the grid, score every setting, and write results.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    jobs = [(lin, ang, size, seed) for lin in LINEAR for ang in ANGULAR for size in ("small", "large") for seed in SEEDS]
    pooled: dict[tuple[float, float, str], list[np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for lin, ang, size, samples in pool.map(run, *zip(*jobs, strict=True)):
            pooled.setdefault((lin, ang, size), []).append(samples)
    settings = []
    for lin in LINEAR:
        for ang in ANGULAR:
            measures = {}
            for size in ("small", "large"):
                rows = np.vstack(pooled[(lin, ang, size)])
                measures[f"{size} speed"] = float(np.hypot(rows[:, 4], rows[:, 5]).mean())
                measures[f"{size} turning sd"] = float(rows[:, 6].std())
            score = sum(math.log(measures[k] / TARGETS[k]) ** 2 for k in TARGETS)
            settings.append({"linear_factor": lin, "angular_factor": ang, "measures": measures, "score": score})
    best = min(settings, key=lambda s: float(s["score"]))  # type: ignore[arg-type]
    result = {"seconds": round(time.time() - begun, 1), "targets": TARGETS, "step4": STEP4,
              "settings": settings, "chosen": best}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
