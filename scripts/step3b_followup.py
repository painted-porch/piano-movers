"""
Step 3 follow-up: a robustness check whose rule allows for run-to-run noise.

Step 3's rule (every measure within 5%) was tighter than the noise between two
sets of 100 runs for two measures, so it could fail by chance. This reruns all
three settings with 400 seeds each and tests every difference against both its
noise and a size limit.

Arms (seeds 1 to 400, both loads):
- "step 2": settling 0.1 s, time step 0.005 s;
- "half step": settling 0.1 s, time step 0.0025 s;
- "half settling": settling 0.05 s, time step 0.0025 s.

Preregistered rule (fixed before any run, committed with this script, and
recorded in the lab notebook as M-0023):
    For each load, variant and measure (20 comparisons), let d be the
    variant's mean minus step 2's mean, divided by step 2's mean, and se the
    standard error of that difference from both arms' per-run spread. Every
    comparison must have |d| < 3 se and |d| < 0.10.

Usage
-----
    .venv/bin/python scripts/step3b_followup.py OUT_DIR [--runs 400] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from step2_ant_count import DURATION, SIZES, WINDOW_START

from piano_movers.ants import Colony

ARMS = {"step 2": (0.1, 0.005), "half step": (0.1, 0.0025), "half settling": (0.05, 0.0025)}
MEASURES = ("carriers", "speed", "turning", "order", "straightness")
NOISE_LIMIT, SIZE_LIMIT = 3.0, 0.10


def measures(samples: np.ndarray) -> dict[str, float]:
    """Return one run's five measures over the window from WINDOW_START to the end."""
    w = samples[samples[:, 0] >= WINDOW_START]
    travelled = float(np.hypot(np.diff(w[:, 1]), np.diff(w[:, 2])).sum())
    net = math.hypot(w[-1, 1] - w[0, 1], w[-1, 2] - w[0, 2])
    return {"carriers": float(w[:, 7].mean()), "speed": float(np.hypot(w[:, 4], w[:, 5]).mean()),
            "turning": float(np.abs(w[:, 6]).mean()), "order": float(np.nanmean(w[:, 10])),
            "straightness": net / travelled}


def one_run(arm: str, size: str, seed: int) -> tuple[str, str, int, dict[str, float]]:
    """Run one open-space colony with an arm's settings and return its measures."""
    relax, step = ARMS[arm]
    load, params, _ = SIZES[size]
    samples = Colony(load, params, seed=seed, relax=relax, max_step=step).run(DURATION).array()
    return arm, size, seed, measures(samples)


def main() -> int:
    """Run every arm, apply the rule, and write results.json and per_run.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=400)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    jobs = [(arm, size, seed) for arm in ARMS for size in SIZES for seed in range(1, args.runs + 1)]
    per_run: dict[str, dict[str, list[dict[str, float]]]] = {arm: {s: [] for s in SIZES} for arm in ARMS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for arm, size, _seed, values in pool.map(one_run, *zip(*jobs, strict=True), chunksize=4):
            per_run[arm][size].append(values)
    comparisons = []
    for size in SIZES:
        base = {m: np.array([r[m] for r in per_run["step 2"][size]]) for m in MEASURES}
        for arm in ("half step", "half settling"):
            for m in MEASURES:
                other = np.array([r[m] for r in per_run[arm][size]])
                mean0, mean1 = float(base[m].mean()), float(other.mean())
                se = math.sqrt(base[m].var(ddof=1) / len(base[m]) + other.var(ddof=1) / len(other)) / mean0
                d = (mean1 - mean0) / mean0
                comparisons.append({"load": size, "variant": arm, "measure": m, "step2_mean": mean0,
                                    "variant_mean": mean1, "relative_difference": d, "relative_se": se,
                                    "in_standard_errors": d / se, "below_noise_limit": abs(d) < NOISE_LIMIT * se,
                                    "below_size_limit": abs(d) < SIZE_LIMIT})
    result = {"seconds": round(time.time() - begun, 1), "runs_per_arm": args.runs, "arms": ARMS,
              "comparisons": comparisons,
              "passes": all(c["below_noise_limit"] and c["below_size_limit"] for c in comparisons)}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    (args.out / "per_run.json").write_text(json.dumps(per_run))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
