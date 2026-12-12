"""
Robustness, free part: rule-ant colonies on an in-memory board, one setting changed at a time.

No model and no Marcus kernel is used, so it costs nothing. Every arm is played
like a step 7 colony (``piano_movers.sweep``), judged at 620 simulated seconds
(the judging turn agreed before the baselines) and at 900.

Arms
----
- ``rule`` and ``dice``: the paper's rule and pure chance, seeds 1 to 100, to
  tighten the 5-seed baselines (4 of 5 and 0 of 5 by turn 900).
- ``hold+25``, ``hold+50``, ``hold+75``: the rule with that share of its pulls
  turned into holding on. Haiku ants held on in 57% of their answers under grip
  vision, 81% under load vision and 59% under board vision; this asks whether
  holding as much as the load-vision ants did stalls a colony by itself.
- ``informed-0`` to ``informed-always``: how long a new ant pulls toward the next
  opening (the paper's ~11 s is the ``rule`` arm). Always knowing the way stands
  in for an ant that sees the openings.
- ``turn-0.5s``, ``turn-2s``: the turn length, fixed at 1 s by choice.
- ``agents-10``, ``agents-15``: the number of agents, fixed at 30 by choice.

Usage
-----
    .venv/bin/python scripts/robustness_free_sweep.py OUT_DIR [--seeds 50] [--workers 14]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from step4_puzzle import CONDITIONS

from piano_movers.sweep import Arm, free_colony

JUDGE_SECONDS = 620.0
ALWAYS = 1e9


def arms() -> list[tuple[Arm, int]]:
    """Return every arm with how many seeds it runs (baselines run twice as many)."""
    return [
        (Arm("rule"), 2), (Arm("dice", brain="dice"), 2),
        (Arm("hold+25", hold_extra=0.25), 1), (Arm("hold+50", hold_extra=0.50), 1),
        (Arm("hold+75", hold_extra=0.75), 1),
        (Arm("informed-0", informed_seconds=0.0), 1), (Arm("informed-5.5s", informed_seconds=5.5), 1),
        (Arm("informed-22s", informed_seconds=22.0), 1), (Arm("informed-44s", informed_seconds=44.0), 1),
        (Arm("informed-always", informed_seconds=ALWAYS), 1),
        (Arm("turn-0.5s", turn_seconds=0.5), 1), (Arm("turn-2s", turn_seconds=2.0), 1),
        (Arm("agents-10", agents=10), 1), (Arm("agents-15", agents=15), 1),
    ]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    Return the 95% Wilson interval for k successes in n.

    Parameters
    ----------
    k, n : int
        Successes and trials.
    z : float
        The normal quantile.

    Returns
    -------
    tuple[float, float]
        Lower and upper bounds, as fractions.
    """
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def run_one(job: tuple[Arm, int]) -> dict[str, Any]:
    """Play one colony of the small, skirted puzzle (step 7's condition)."""
    arm, seed = job
    board, load, params, _ = CONDITIONS["small, with skirt"]
    begun = time.perf_counter()
    row = free_colony(board, load, params, arm, seed)
    row["wall_seconds"] = round(time.perf_counter() - begun, 2)
    return row


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return each arm's solved counts at 620 s and 900 s, with intervals and the mean hold share."""
    out = []
    for arm, _ in arms():
        mine = [r for r in rows if r["arm"] == arm.name]
        n = len(mine)
        by_judge = sum(r["solved"] and r["solved_seconds"] <= JUDGE_SECONDS for r in mine)
        by_end = sum(r["solved"] for r in mine)
        out.append({"arm": arm.name, "n": n, "solved_by_620s": by_judge, "ci95_620s": wilson(by_judge, n),
                    "solved_by_900s": by_end, "ci95_900s": wilson(by_end, n),
                    "hold_share": sum(r["hold_share"] for r in mine) / n if n else math.nan,
                    "ever_in_dead_end": sum("b" in r["states_in_order"] for r in mine),
                    "median_dead_end_seconds": sorted(r["dead_end_seconds"] for r in mine)[n // 2] if n else None})
    return out


def main() -> int:
    """Run every arm and write ``colonies.jsonl`` and ``summary.json``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    jobs = [(arm, seed) for arm, times in arms() for seed in range(1, args.seeds * times + 1)]
    begun = time.time()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.out / "colonies.jsonl").open("w") as sink:
        for row in pool.map(run_one, jobs, chunksize=1):
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
    summary = {"piano_movers": code, "condition": "small, with skirt", "judge_seconds": JUDGE_SECONDS,
               "seeds_per_arm": args.seeds, "baseline_seeds": 2 * args.seeds, "colonies": len(rows),
               "wall_seconds": round(time.time() - begun, 1), "spent_usd": 0.0, "arms": summarise(rows)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for a in summary["arms"]:
        print(f"{a['arm']:16s} n={a['n']:3d}  by620 {a['solved_by_620s']:3d}  by900 {a['solved_by_900s']:3d}  "
              f"hold {a['hold_share']:.2f}  dead-end {a['ever_in_dead_end']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
