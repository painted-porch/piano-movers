"""
Step 4: the simulated ants in the puzzle, compared with the paper's simulations.

Four conditions, 100 attempts each (seeds 1 to 100), on the simulated boards
of Supplementary Table S2: small and large groups, each with the plain load
and with the "skirt" (the load grown by a rim standing in for the ants'
bodies). Every attempt starts with no ants on the load, the load in the middle
of the first chamber with its short crossbar toward the exit, and runs until
the load reaches state h (solved) or has travelled 420 second-chamber widths
of path (Eq. 2), or 4 simulated hours.

Preregistered rule (fixed before any run, committed with this script):
    For each condition, the fraction of attempts solved within a path length
    of 100, 200, 300 and 400 second-chamber widths must lie within 15
    percentage points of the paper's simulation curve in Fig. S4a (values read
    by eye from the figure, listed in PAPER below). All 16 comparisons must hold.

Reported as observations, without a rule: carriers on the load during attempts
(Table S2: 3.8 +- 1.7 small, 50.8 +- 8.6 large), speed and turning
distributions (Fig. S8), how long the order parameter stays above 0.3 while
the load is in state a (Table S4, confined), and visits to the dead end b.

Usage
-----
    .venv/bin/python scripts/step4_puzzle.py OUT_DIR [--runs 100] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from piano_movers.ants import LARGE, SMALL, Colony, Params
from piano_movers.geometry import (
    ANT_SIM_LARGE,
    ANT_SIM_LARGE_LOAD,
    ANT_SIM_LARGE_SKIRT_LOAD,
    ANT_SIM_SMALL,
    ANT_SIM_SMALL_LOAD,
    ANT_SIM_SMALL_SKIRT_LOAD,
    Board,
    Load,
)
from piano_movers.states import STATES, state_arrays

#: (board, load, parameters, rav from Table S2) for each condition.
CONDITIONS: dict[str, tuple[Board, Load, Params, float]] = {
    "small, no skirt": (ANT_SIM_SMALL, ANT_SIM_SMALL_LOAD, SMALL, 0.92),
    "small, with skirt": (ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, SMALL, 0.92),
    "large, no skirt": (ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD, LARGE, 7.30),
    "large, with skirt": (ANT_SIM_LARGE, ANT_SIM_LARGE_SKIRT_LOAD, LARGE, 7.30),
}
#: Fig. S4a, the paper's simulation curves: percent solved within 100, 200, 300, 400 widths (read by eye).
PAPER = {"small, no skirt": (15, 51, 77, 88), "small, with skirt": (3, 13, 30, 47),
         "large, no skirt": (41, 90, 98, 100), "large, with skirt": (42, 85, 94, 99)}
CHECKPOINTS = (100, 200, 300, 400)
TOLERANCE = 15.0
PATH_CAP, TIME_CAP = 420.0, 4 * 3600.0
KEEP_EVERY = 5


def attempt(condition: str, seed: int, options: dict[str, object] | None = None,
            start: tuple[float, float, float] | None = None, params: Params | None = None,
            time_cap: float = TIME_CAP) -> dict[str, object]:
    """
    Run one attempt and return its outcome and a thinned record of it.

    ``options`` are passed to :class:`Colony`, ``start`` replaces the default
    starting pose, ``params`` replaces the condition's parameters and
    ``time_cap`` the 4-hour limit; with none of them, this is exactly step 4's
    attempt.
    """
    board, load, default_params, r_av = CONDITIONS[condition]
    params = params or default_params
    begin = start if start is not None else (board.slit1 / 2, board.breadth / 2, 0.0)
    colony = Colony(load, params, seed=seed, board=board, start=begin, **(options or {}))  # type: ignore[arg-type]
    path, seen, solved = 0.0, 0, False
    h = STATES.index("h")
    while not solved and path < PATH_CAP and colony.t < time_cap:
        colony.next_event()
        rows = colony.trace.rows
        while seen < len(rows):
            if seen > 0:
                a, b = rows[seen - 1], rows[seen]
                turn = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
                path += math.sqrt((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2 + (r_av * turn) ** 2) / board.d_cor
            if int(state_arrays(board, load, np.array(rows[seen][1]), np.array(rows[seen][2]),
                                np.array(rows[seen][3]))) == h:
                solved = True
            seen += 1
    samples = colony.trace.array()
    states = state_arrays(board, load, samples[:, 1], samples[:, 2], samples[:, 3])
    fine = None if colony.fine_path is None else colony.fine_path / board.d_cor
    return {"condition": condition, "seed": seed, "solved": solved, "path_dcor": path, "seconds": colony.t,
            "fine_path_dcor": fine, "samples": samples[::KEEP_EVERY], "states": states[::KEEP_EVERY]}


def stretches_in_a(samples: np.ndarray, states: np.ndarray, r_av: float, d_cor: float) -> tuple[list[float], list[float]]:
    """Return time and path length of each stretch in state a with order parameter above 0.3."""
    flag = (states == STATES.index("a")) & (np.nan_to_num(samples[:, 10]) > 0.3)
    times, lengths, start = [], [], None
    for k, on in enumerate(np.append(flag, False)):
        if on and start is None:
            start = k
        elif not on and start is not None:
            if k - 1 > start:
                seg = samples[start:k]
                turn = np.diff(np.unwrap(seg[:, 3]))
                times.append(float(seg[-1, 0] - seg[0, 0]))
                lengths.append(float(np.sqrt(np.diff(seg[:, 1]) ** 2 + np.diff(seg[:, 2]) ** 2
                                             + (r_av * turn) ** 2).sum() / d_cor))
            start = None
    return times, lengths


def main() -> int:
    """Run every attempt, apply the rule, and write results.json and attempts.npz."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    begun = time.time()
    jobs = [(c, seed) for c in CONDITIONS for seed in range(1, args.runs + 1)]
    jobs.sort(key=lambda j: j[0].startswith("small"))
    outcomes: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(attempt, *zip(*jobs, strict=True)))
    summary: dict[str, object] = {"seconds": round(time.time() - begun, 1), "runs": args.runs,
                                  "path_cap_dcor": PATH_CAP, "conditions": {}}
    comparisons = []
    arrays: dict[str, np.ndarray] = {}
    for condition, (board, _load, _params, r_av) in CONDITIONS.items():
        mine = [o for o in outcomes if o["condition"] == condition]
        solved_at = np.array([float(o["path_dcor"]) if o["solved"] else math.inf for o in mine])  # type: ignore[arg-type]
        curve = {c: float(100 * (solved_at <= c).mean()) for c in CHECKPOINTS}
        for c, paper in zip(CHECKPOINTS, PAPER[condition], strict=True):
            comparisons.append({"condition": condition, "path_dcor": c, "paper_percent": paper,
                                "ours_percent": curve[c], "gap_points": curve[c] - paper,
                                "within_15_points": abs(curve[c] - paper) <= TOLERANCE})
        carriers, speeds, spins, a_times, a_lengths, b_visits = [], [], [], [], [], 0
        for o in mine:
            s, st = o["samples"], o["states"]
            assert isinstance(s, np.ndarray) and isinstance(st, np.ndarray)
            carriers.append(float(s[s[:, 0] >= 60, 7].mean()) if (s[:, 0] >= 60).any() else float("nan"))
            speeds += np.hypot(s[:, 4], s[:, 5]).tolist()
            spins += s[:, 6].tolist()
            t, length = stretches_in_a(s, st, r_av, board.d_cor)
            a_times += t
            a_lengths += length
            b_visits += int((st == STATES.index("b")).any())
            arrays[f"{condition}|{o['seed']}|samples"] = s
            arrays[f"{condition}|{o['seed']}|states"] = st
        summary["conditions"][condition] = {  # type: ignore[index]
            "solved": int(sum(bool(o["solved"]) for o in mine)), "percent_solved_within": curve,
            "paper_percent_solved_within": dict(zip(CHECKPOINTS, PAPER[condition], strict=True)),
            "median_path_dcor_of_solved": float(np.median(solved_at[np.isfinite(solved_at)]))
            if np.isfinite(solved_at).any() else None,
            "carriers_mean_after_60s": float(np.nanmean(carriers)), "carriers_sd_across_runs": float(np.nanstd(carriers)),
            "speed_mean_cm_per_s": float(np.mean(speeds)), "angular_speed_sd_rad_per_s": float(np.std(spins)),
            "speed_histogram": np.histogram(speeds, bins=24, range=(0, 1.2))[0].tolist(),
            "angular_histogram": np.histogram(spins, bins=40, range=(-1, 1))[0].tolist(),
            "stretches_in_a_above_0_3": len(a_times),
            "stretch_in_a_mean_seconds": float(np.mean(a_times)) if a_times else None,
            "stretch_in_a_mean_dcor": float(np.mean(a_lengths)) if a_lengths else None,
            "attempts_that_entered_b": b_visits,
        }
    summary["comparisons"] = comparisons
    summary["passes"] = all(c["within_15_points"] for c in comparisons)
    (args.out / "results.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(args.out / "attempts.npz", **arrays)  # type: ignore[arg-type]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
