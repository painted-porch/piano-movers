"""
Diagnostic 4a: the small puzzle again, with the physics engine in centimetres instead of millimetres.

Box2D adds a skin of 0.01 units around every shape. Step 4 ran the small
board in millimetres, where the skin is 0.01 mm; in centimetres it is 0.1 mm,
about the clearance of the small puzzle's tight passages. If the authors ran
in centimetres, their small groups faced a narrower puzzle than ours.

Rule (fixed before the runs, recorded in the lab notebook as M-0028):
    "explains" if, for both small conditions, every checkpoint is within 15
    points of the paper's Fig. S4a value; "explains part" if every checkpoint
    moves toward the paper's value by at least half of step 4's gap;
    otherwise "does not explain".

Usage
-----
    .venv/bin/python scripts/step4a_units.py STEP4_DIR OUT_DIR [--runs 100] [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from step4_puzzle import CHECKPOINTS, CONDITIONS, KEEP_EVERY, PAPER, PATH_CAP, TIME_CAP, TOLERANCE

from piano_movers.ants import Colony
from piano_movers.states import STATES, state_arrays

SMALL_CONDITIONS = ("small, no skirt", "small, with skirt")


def attempt(condition: str, seed: int) -> dict[str, object]:
    """Run one small-group attempt with Box2D in centimetres, as step 4 does otherwise."""
    board, load, params, r_av = CONDITIONS[condition]
    colony = Colony(load, params, seed=seed, board=board, start=(board.slit1 / 2, board.breadth / 2, 0.0),
                    scale=1.0)
    path, seen, solved = 0.0, 0, False
    h = STATES.index("h")
    while not solved and path < PATH_CAP and colony.t < TIME_CAP:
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
    return {"condition": condition, "seed": seed, "solved": solved, "path_dcor": path, "seconds": colony.t,
            "samples": samples[::KEEP_EVERY], "states": states[::KEEP_EVERY]}


def main() -> int:
    """Run the small conditions in centimetres, compare with step 4 and the paper, and write results.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("step4", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    step4 = json.loads((args.step4 / "results.json").read_text())["conditions"]
    begun = time.time()
    jobs = [(c, seed) for c in SMALL_CONDITIONS for seed in range(1, args.runs + 1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(attempt, *zip(*jobs, strict=True)))
    rows, arrays = [], {}
    for condition in SMALL_CONDITIONS:
        mine = [o for o in outcomes if o["condition"] == condition]
        solved_at = np.array([float(o["path_dcor"]) if o["solved"] else math.inf for o in mine])  # type: ignore[arg-type]
        for c, paper in zip(CHECKPOINTS, PAPER[condition], strict=True):
            before = float(step4[condition]["percent_solved_within"][str(c)])
            now = float(100 * (solved_at <= c).mean())
            gap_before = before - paper
            moved = (before - now) / gap_before if gap_before else 1.0
            rows.append({"condition": condition, "path_dcor": c, "paper": paper, "step4_mm": before, "now_cm": now,
                         "within_15": abs(now - paper) <= TOLERANCE, "share_of_gap_closed": moved})
        for o in mine:
            arrays[f"{condition}|{o['seed']}|samples"] = o["samples"]
            arrays[f"{condition}|{o['seed']}|states"] = o["states"]
    explains = all(r["within_15"] for r in rows)
    part = all(float(r["share_of_gap_closed"]) >= 0.5 for r in rows)  # type: ignore[arg-type]
    verdict = "explains" if explains else ("explains part" if part else "does not explain")
    result = {"seconds": round(time.time() - begun, 1), "checkpoints": rows, "verdict": verdict,
              "solved": {c: int(sum(bool(o["solved"]) for o in outcomes if o["condition"] == c))
                         for c in SMALL_CONDITIONS},
              "entered_b": {c: int(sum(bool((np.asarray(o["states"]) == STATES.index("b")).any())
                                       for o in outcomes if o["condition"] == c)) for c in SMALL_CONDITIONS}}
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(args.out / "attempts.npz", **arrays)  # type: ignore[arg-type]
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
