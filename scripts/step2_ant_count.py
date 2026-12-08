"""
Step 2: run the ant model in open space and check how many ants hold the load.

Preregistered rule (fixed before any run, committed with this script):
    For each load, the mean number of carriers between 200 s and 400 s,
    averaged over 100 runs (seeds 1 to 100), must lie within 3 standard errors
    of Eq. 12's value with Table S5's rates: 64.62 on the large load, 8.08 on
    the small load. Both must hold for step 2 to pass.

Also measured and reported as observations, without a pass rule, against the
paper's statements about open-space transport (Supplementary Note 2, Table S4
"unconfined", Fig. S9a): speed, turning, the order parameter, how straight the
load travels, and for small groups how long the order parameter stays above
0.3 (the paper: 14.0 +- 1.3 second-chamber widths and 4.1 +- 0.3 s; large
groups never dropped below 0.3).

Usage
-----
    .venv/bin/python scripts/step2_ant_count.py OUT_DIR [--runs 100] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from piano_movers.ants import LARGE, SMALL, Colony, Params, equilibrium_carriers
from piano_movers.geometry import ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD, ANT_SIM_SMALL, ANT_SIM_SMALL_LOAD, Load
from piano_movers.states import path_length

DURATION, WINDOW_START = 400.0, 200.0
M_DIS = 0.3
SIZES = {"small": (ANT_SIM_SMALL_LOAD, SMALL, ANT_SIM_SMALL.d_cor),
         "large": (ANT_SIM_LARGE_LOAD, LARGE, ANT_SIM_LARGE.d_cor)}


def one_run(size: str, seed: int) -> tuple[str, int, np.ndarray]:
    """Run one colony in open space for DURATION seconds and return its samples."""
    load, params, _ = SIZES[size]
    trace = Colony(load, params, seed=seed).run(DURATION)
    return size, seed, trace.array()


def episodes_above(samples: np.ndarray, load: Load, d_cor: float) -> tuple[list[float], list[float]]:
    """Return the duration (s) and path length (second-chamber widths) of each stretch with order above M_DIS."""
    order = np.nan_to_num(samples[:, 10], nan=0.0)
    above = order > M_DIS
    times, lengths = [], []
    start = None
    for k, flag in enumerate(above):
        if flag and start is None:
            start = k
        if (not flag or k == len(above) - 1) and start is not None:
            end = k
            if end > start:
                times.append(float(samples[end, 0] - samples[start, 0]))
                lengths.append(path_length(samples[start:end + 1, 1:4], load.r_av_paper(), d_cor))
            start = None
    return times, lengths


def summarise(size: str, runs: dict[int, np.ndarray]) -> dict[str, object]:
    """Apply the preregistered rule to one load size and gather the observations."""
    load, params, d_cor = SIZES[size]
    expected = equilibrium_carriers(params)
    means, speeds, spins, orders, straight, below = [], [], [], [], [], []
    ep_times, ep_lengths = [], []
    for samples in runs.values():
        window = samples[samples[:, 0] >= WINDOW_START]
        means.append(window[:, 7].mean())
        speeds.append(np.hypot(window[:, 4], window[:, 5]).mean())
        spins.append(np.abs(window[:, 6]).mean())
        orders.append(np.nanmean(window[:, 10]))
        travelled = np.hypot(np.diff(window[:, 1]), np.diff(window[:, 2])).sum()
        straight.append(math.hypot(window[-1, 1] - window[0, 1], window[-1, 2] - window[0, 2]) / travelled)
        below.append(float((np.nan_to_num(window[:, 10], nan=0.0) <= M_DIS).mean()))
        t, length = episodes_above(window, load, d_cor)
        ep_times += t
        ep_lengths += length
    means_a = np.array(means)
    mean, se = float(means_a.mean()), float(means_a.std(ddof=1) / math.sqrt(len(means_a)))
    return {
        "load": size, "runs": len(runs), "expected_eq12": expected,
        "mean_carriers": mean, "standard_error": se, "gap_in_standard_errors": (mean - expected) / se,
        "passes": abs(mean - expected) <= 3 * se,
        "carriers_per_run_min_max": [float(means_a.min()), float(means_a.max())],
        "speed_cm_per_s": float(np.mean(speeds)), "turning_rad_per_s": float(np.mean(spins)),
        "order_parameter_mean": float(np.mean(orders)),
        "straightness_net_over_travelled": float(np.mean(straight)),
        "share_of_time_order_at_or_below_0_3": float(np.mean(below)),
        "stretches_above_0_3": len(ep_times),
        "stretch_mean_seconds": float(np.mean(ep_times)) if ep_times else None,
        "stretch_mean_dcor": float(np.mean(ep_lengths)) if ep_lengths else None,
    }


def main() -> int:
    """Run every colony, apply the rule, and write results.json and traces.npz."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    jobs = [(size, seed) for size in SIZES for seed in range(1, args.runs + 1)]
    results: dict[str, dict[int, np.ndarray]] = {size: {} for size in SIZES}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for size, seed, samples in pool.map(one_run, *zip(*jobs, strict=True)):
            results[size][seed] = samples
    sizes = [summarise(size, results[size]) for size in SIZES]
    summary: dict[str, object] = {"seconds": round(time.time() - begun, 1), "duration_s": DURATION, "window_start_s": WINDOW_START,
               "params": {size: vars(SIZES[size][1]) for size in SIZES},
               "sizes": sizes, "passes": all(s["passes"] for s in sizes)}
    (args.out / "results.json").write_text(json.dumps(summary, indent=2, default=float))
    arrays = {f"{size}_{seed}": a for size in results for seed, a in results[size].items()}
    np.savez_compressed(args.out / "traces.npz", **arrays)  # type: ignore[arg-type]
    print(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Params", "main"]
