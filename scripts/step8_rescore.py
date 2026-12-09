"""
Step 8, re-scoring: score each dead-end answer by what it would do to the load, in the simulator.

The stuck-moment probe scored a pull as good when it pointed at the first
opening. From the dead end that is the wrong test: the load leaves the dead
end by drawing its short crossbar back out of the first slit. This rebuilds
each dead-end moment in the simulator (``piano_movers.rescore``), gives the
probed ant's place each answer in turn, runs one second, and compares the
short crossbar's depth past the slit with what it would be had the ant only
held on. Free: no model is called.

It also splits the scores by whether the probed ant had just arrived and so
had been told the direction of the next opening, which from the dead end
points deeper.

It first checks the rebuilt moments: replaying the ant's own answer from the
run must land the load where the run's record says it went.

Usage
-----
    .venv/bin/python scripts/step8_rescore.py OUT.json PROBE_DIR [PROBE_DIR ...]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

from step4_puzzle import CONDITIONS

from piano_movers.rescore import depth, one_second

STEP7 = Path.home() / "marcus-experiments/piano-movers/step7"
DEAD_END = "stuck in the dead end"
#: Depth differences within this many cm of holding on count as no difference (1 micrometre).
SAME_CM = 1e-4
#: A rebuilt moment counts as faithful when its replay lands within this share of the load's actual movement.
FAITHFUL = 0.1


def main() -> int:
    """Re-score every dead-end answer in the given probe folders."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("probes", type=Path, nargs="+")
    args = parser.parse_args()
    board, load, params, _ = CONDITIONS["small, with skirt"]
    rows: dict[str, dict[int, dict[str, Any]]] = {}
    moments: dict[int, dict[str, Any]] = {}
    answers: list[tuple[str, int, list[Any] | None]] = []
    for probe in args.probes:
        for m in json.loads((probe / "plan.json").read_text())["moments"]:
            if m["situation"] == DEAD_END:
                moments[m["id"]] = m
        for line in (probe / "calls.jsonl").read_text().splitlines():
            call = json.loads(line)
            if call["situation"] == DEAD_END:
                answers.append((call["brain"], call["moment"], call["action"]))
    for m in moments.values():
        answers.append(("Haiku 5.5, thinking off, in the run itself", m["id"], m["action"]))

    def pair(m: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        turns = rows.setdefault(m["run"], {json.loads(line)["turn"]: json.loads(line)
                                           for line in (STEP7 / m["run"] / "turns.jsonl").read_text().splitlines()})
        return turns[m["turn"] - 1], turns[m["turn"]]

    held: dict[int, float] = {}
    faithful = 0
    for mid, m in moments.items():
        before, after = pair(m)
        replay = one_second(board, load, params, before, after, m["sense"], m["action"])
        moved = abs(after["x"] - before["x"]) + abs(after["y"] - before["y"])
        error = abs(replay[0] - after["x"]) + abs(replay[1] - after["y"])
        faithful += error <= FAITHFUL * moved
        held[mid] = depth(board, load, one_second(board, load, params, before, after, m["sense"], ["hold", 0.0]))
    groups: dict[tuple[str, str], list[float]] = {}
    told: dict[tuple[str, bool], list[float]] = {}
    for brain, mid, action in answers:
        m = moments[mid]
        before, after = pair(m)
        change = depth(board, load, one_second(board, load, params, before, after, m["sense"], action)) - held[mid]
        groups.setdefault((brain, m["vision"]), []).append(change)
        told.setdefault((brain, m["sense"].get("exit_angle_deg") is not None), []).append(change)
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    result = {
        "piano_movers": code, "probes": [str(p) for p in args.probes], "moments": len(moments),
        "faithful_moments": faithful, "faithful_means": f"replaying the run's own answer lands within "
                                                        f"{FAITHFUL:.0%} of the load's actual movement",
        "same_within_cm": SAME_CM,
        "measure": "short crossbar's depth past the first slit after one second, minus its depth had the ant held on; "
                   "negative = drew the load back out of the dead end",
        "scores": [{"brain": b, "vision": v, "answers": len(c), "draws_out": sum(x < -SAME_CM for x in c),
                    "pushes_in": sum(x > SAME_CM for x in c), "no_difference": sum(abs(x) <= SAME_CM for x in c),
                    "mean_change_um": round(statistics.mean(c) * 1e4, 2)}
                   for (b, v), c in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0]))],
        "told_the_way_means": "the ant had arrived less than 1/k_forget (about 11 s) before, so its message gave the "
                              "direction of the next opening; load and board vision together",
        "by_told_the_way": [{"brain": b, "told_the_way": t, "answers": len(c), "draws_out": sum(x < -SAME_CM for x in c),
                             "pushes_in": sum(x > SAME_CM for x in c), "no_difference": sum(abs(x) <= SAME_CM for x in c)}
                            for (b, t), c in sorted(told.items())],
    }
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
