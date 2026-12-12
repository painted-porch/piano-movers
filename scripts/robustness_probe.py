"""
Robustness probe: re-ask recorded stuck moments under other visions, wordings, scrambled views and no goal.

Every call is to Haiku 5.5 with thinking off, as the colonies ran, 3 times per
question. The moments are the 120 of the step 8 probe (60 from the load-vision
runs, 60 from the board-vision runs; 60 in the dead end, 60 in the start chamber)
and, for P5, 60 new ones from the grip-vision runs (seeds 1 and 2, 30 in the dead
end and 30 in the start chamber, picked with seed 8 as before).

Probes
------
- P1, how much is shown: each moment drawn at grip, pose, load and board vision
  (the drawing a moment was recorded at is not re-asked: the step 8 probe's three
  Haiku answers to it are used).
- P2, scrambled null: each moment at load and board vision with the shared view
  taken from another moment (a fixed derangement, seed 11).
- P3, rewording: both paraphrases at grip, load and board vision.
- P4, goal removed: the goal-free instructions at grip, load and board vision.
- P5, grip-run moments: original, both paraphrases and goal-free, at grip vision.
- R (``analyse``): every dead-end answer re-scored in the simulator, as
  ``step8_rescore.py`` does. Free.

Spending: every call reserves its worst case (instructions and message at two
characters a token, plus the full 4096-token answer allowance) and is refused if
spent plus open reserves could pass ``--stop-usd`` (default $2.00), counted over
the smoke and the full run together. Prices: $0.10 and $0.50 per million input and
output tokens, from the provider's token counts.

Usage
-----
    .venv/bin/python scripts/robustness_probe.py OUT_DIR plan
    .venv/bin/python scripts/robustness_probe.py OUT_DIR smoke      # 10 calls per probe
    .venv/bin/python scripts/robustness_probe.py OUT_DIR go
    .venv/bin/python scripts/robustness_probe.py OUT_DIR analyse
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from step4_puzzle import CONDITIONS

from piano_movers.ant_brain import parse_action
from piano_movers.probe import load_moments, pick, toward_opening
from piano_movers.rescore import depth, one_second
from piano_movers.robust_probe import Budget, instructions, message

RUNS = Path.home() / "marcus-experiments/piano-movers"
STEP7, STEP8 = RUNS / "step7", RUNS / "step8"
MODEL, PRICE, MAX_TOKENS = "claude-haiku-5-5", (0.10, 0.50), 4096
MEASURED_USD = 0.000209
TOO_DEAR = 1.5
REPEATS = 3
SMOKE_PER_PROBE = 10
DEAD_END, START = "stuck in the dead end", "in the start chamber"
NATIVE_BRAIN = "Haiku 5.5, thinking off"
SAME_CM, FAITHFUL = 1e-4, 0.1


def moments() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the 120 step 8 moments and the 60 grip-run moments."""
    base = json.loads((STEP8 / "probe/plan.json").read_text())["moments"]
    grip: list[dict[str, Any]] = []
    for situation, states in ((DEAD_END, {"b"}), (START, {"a"})):
        found = [m for s in (1, 2) for m in load_moments(STEP7 / f"haiku-grip-seed{s}", states)]
        for m in pick(found, 30, 8):
            grip.append({**m, "vision": "grip", "situation": situation, "id": 1000 + len(grip)})
    return base, grip


def derangement(n: int, seed: int) -> list[int]:
    """Return a random permutation of range(n) that moves every index."""
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n).tolist()
        if all(i != p for i, p in enumerate(perm)):
            return [int(p) for p in perm]


def plan() -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Return every question to ask (one per repeat) and the moments by id."""
    base, grip = moments()
    by_id = {m["id"]: m for m in base + grip}
    other = derangement(len(base), 11)
    questions: list[dict[str, Any]] = []

    def add(probe: str, m: dict[str, Any], vision: str, wording: str, scrambled_from: int | None = None) -> None:
        for repeat in range(REPEATS):
            questions.append({"probe": probe, "moment": m["id"], "situation": m["situation"],
                              "source_vision": m["vision"], "rendering": vision, "wording": wording,
                              "scrambled_from": scrambled_from, "repeat": repeat})

    for m in base:
        for vision in ("grip", "pose", "load", "board"):
            if vision != m["vision"]:
                add("P1", m, vision, "original")
    for i, m in enumerate(base):
        for vision in ("load", "board"):
            add("P2", m, vision, "original", scrambled_from=base[other[i]]["id"])
    for wording in ("reworded-a", "reworded-b"):
        for m in base:
            for vision in ("grip", "load", "board"):
                add("P3", m, vision, wording)
    for m in base:
        for vision in ("grip", "load", "board"):
            add("P4", m, vision, "goal-free")
    for m in grip:
        for wording in ("original", "reworded-a", "reworded-b", "goal-free"):
            add("P5", m, "grip", wording)
    return questions, by_id


def render(q: dict[str, Any], by_id: dict[int, dict[str, Any]]) -> tuple[str, str]:
    """Return the instructions and message for one question."""
    board, load, _, _ = CONDITIONS["small, with skirt"]
    m = by_id[q["moment"]]
    view_from = by_id[q["scrambled_from"]]["sense"] if q["scrambled_from"] is not None else None
    return (instructions(q["rendering"], q["wording"]),
            message(m["sense"], q["rendering"], q["wording"], board, load, view_from=view_from))


def key(q: dict[str, Any]) -> str:
    """Return a question's identity, to skip questions already answered."""
    return "|".join(str(q[k]) for k in ("probe", "moment", "rendering", "wording", "scrambled_from", "repeat"))


def worst(system: str, prompt: str) -> float:
    """Return the most one call can cost."""
    return ((len(system) + len(prompt)) / 2 * PRICE[0] + MAX_TOKENS * PRICE[1]) / 1e6


def spent_so_far(out: Path) -> float:
    """Return what every recorded call of this probe cost, smoke and full run together."""
    total = 0.0
    for name in ("smoke-calls.jsonl", "calls.jsonl"):
        path = out / name
        if path.exists():
            total += sum(json.loads(line)["usd"] for line in path.read_text().splitlines() if line.strip())
    return total


def ask_all(out: Path, questions: list[dict[str, Any]], by_id: dict[int, dict[str, Any]], sink_name: str,
            stop_usd: float, workers: int) -> dict[str, Any]:
    """
    Ask every question once, under the budget, appending each call to ``out/sink_name``.

    Returns
    -------
    dict[str, Any]
        ``asked``, ``refused`` (questions not asked because of the stop line) and ``stopped``.
    """
    import anthropic

    key_value = os.environ.get("CLAUDE_API_KEY")
    if not key_value:
        raise SystemExit("CLAUDE_API_KEY is not set")
    client = anthropic.Anthropic(api_key=key_value, timeout=180.0, max_retries=2)
    del key_value
    budget = Budget(stop_usd, spent_so_far(out))
    lock = threading.Lock()
    state: dict[str, Any] = {"asked": 0, "refused": 0, "stopped": None}

    def one(q: dict[str, Any]) -> None:
        if state["stopped"]:
            with lock:
                state["refused"] += 1
            return
        system, prompt = render(q, by_id)
        reserve = worst(system, prompt)
        if not budget.reserve(reserve):
            with lock:
                state["refused"] += 1
                state["stopped"] = f"stop line ${stop_usd:.2f}: ${budget.spent_usd:.4f} spent"
            return
        row: dict[str, Any] = {**q, "model": MODEL, "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
                               "prompt": prompt}
        begun = time.perf_counter()
        try:
            reply = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=system,
                                           thinking={"type": "disabled"},
                                           messages=[{"role": "user", "content": prompt}])
        except Exception as error:  # noqa: BLE001 - a failed call is recorded and charged its worst case
            row.update(ok=False, error=str(error)[:500], usd=reserve, action=None)
        else:
            text = "".join(str(getattr(b, "text", "")) for b in reply.content if getattr(b, "type", "") == "text")
            action = parse_action(text)
            tin, tout = int(reply.usage.input_tokens), int(reply.usage.output_tokens)
            row.update(ok=True, answer=text.strip(), action=None if action is None else [action.kind, action.angle_deg],
                       input_tokens=tin, output_tokens=tout, usd=(tin * PRICE[0] + tout * PRICE[1]) / 1e6,
                       stop_reason=getattr(reply, "stop_reason", None))
        row["ms"] = round((time.perf_counter() - begun) * 1000, 1)
        budget.settle(reserve, row["usd"])
        with lock:
            state["asked"] += 1
            with (out / sink_name).open("a") as sink:
                sink.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, questions))
    (out / "spend.json").write_text(json.dumps({"spent_usd": round(spent_so_far(out), 6), "stop_usd": stop_usd,
                                                "model": MODEL, "price_per_million": PRICE}, indent=2))
    return state


def smoke_questions(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return 10 questions per probe, picked with seed 5, marked as smoke."""
    rng = np.random.default_rng(5)
    chosen: list[dict[str, Any]] = []
    for probe in ("P1", "P2", "P3", "P4", "P5"):
        mine = [q for q in questions if q["probe"] == probe]
        for i in sorted(rng.choice(len(mine), size=SMOKE_PER_PROBE, replace=False).tolist()):
            chosen.append({**mine[i], "smoke": True})
    return chosen


# ----- analysis --------------------------------------------------------------------------------------------


def _rows(out: Path) -> list[dict[str, Any]]:
    """Return the full run's answers plus the step 8 Haiku answers to each moment as it was recorded."""
    rows = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines() if line.strip()]
    for line in (STEP8 / "probe/calls.jsonl").read_text().splitlines():
        call = json.loads(line)
        if call["brain"] == NATIVE_BRAIN:
            rows.append({"probe": "native", "moment": call["moment"], "situation": call["situation"],
                         "source_vision": call["vision"], "rendering": call["vision"], "wording": "original",
                         "scrambled_from": None, "repeat": call["repeat"], "ok": call["ok"], "action": call["action"],
                         "usd": 0.0})
    return rows


def condition(row: dict[str, Any]) -> str:
    """Name a row's condition: rendering, wording, and whether the view was scrambled."""
    name = f"{row['rendering']}/{row['wording']}"
    return name + "/scrambled" if row["scrambled_from"] is not None else name


def per_moment(rows: list[dict[str, Any]], measure: Callable[[dict[str, Any]], float]) -> dict[str, dict[int, float]]:
    """Return, per condition and moment, the mean of ``measure`` over its answers."""
    acc: dict[str, dict[int, list[float]]] = {}
    for r in rows:
        acc.setdefault(condition(r), {}).setdefault(r["moment"], []).append(measure(r))
    return {c: {m: statistics.mean(v) for m, v in ms.items()} for c, ms in acc.items()}


def paired(a: dict[int, float], b: dict[int, float], seed: int = 3) -> dict[str, Any]:
    """
    Compare two conditions moment by moment: mean of a - b, a bootstrap 95% interval, and an exact sign test.

    Returns
    -------
    dict[str, Any]
        ``moments``, ``mean_diff``, ``ci95``, ``a_higher``, ``b_higher``, ``ties`` and ``sign_test_p``
        (two-sided, ties dropped).
    """
    common = sorted(set(a) & set(b))
    d = np.array([a[m] - b[m] for m in common])
    rng = np.random.default_rng(seed)
    boots = [float(rng.choice(d, size=len(d)).mean()) for _ in range(5000)] if len(d) else [float("nan")]
    up, down = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    p = binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
    return {"moments": len(common), "mean_diff": round(float(d.mean()), 4) if len(d) else None,
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "a_higher": up, "b_higher": down, "ties": len(common) - up - down, "sign_test_p": float(p)}


def rescore(rows: list[dict[str, Any]], by_id: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Re-score every dead-end answer on a recorded load or board moment in the simulator (step 8's method)."""
    board, load, params, _ = CONDITIONS["small, with skirt"]
    turns: dict[str, dict[int, dict[str, Any]]] = {}

    def pair(m: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        run = turns.setdefault(m["run"], {json.loads(x)["turn"]: json.loads(x)
                                          for x in (STEP7 / m["run"] / "turns.jsonl").read_text().splitlines()})
        return run[m["turn"] - 1], run[m["turn"]]

    dead = {i: m for i, m in by_id.items() if m["situation"] == DEAD_END and m["vision"] in ("load", "board")}
    held, faithful = {}, 0
    for i, m in dead.items():
        before, after = pair(m)
        replay = one_second(board, load, params, before, after, m["sense"], m["action"])
        moved = abs(after["x"] - before["x"]) + abs(after["y"] - before["y"])
        faithful += abs(replay[0] - after["x"]) + abs(replay[1] - after["y"]) <= FAITHFUL * moved
        held[i] = depth(board, load, one_second(board, load, params, before, after, m["sense"], ["hold", 0.0]))
    scored = [dict(r, in_run=False) for r in rows if r["moment"] in dead]
    scored += [{"moment": i, "rendering": m["vision"], "wording": "in the run", "scrambled_from": None,
                "action": m["action"], "in_run": True} for i, m in dead.items()]
    for r in scored:
        m = dead[r["moment"]]
        before, after = pair(m)
        r["change_cm"] = depth(board, load, one_second(board, load, params, before, after, m["sense"], r["action"])) \
            - held[r["moment"]]
    groups: dict[str, list[float]] = {}
    for r in scored:
        groups.setdefault(condition(r), []).append(r["change_cm"])
    counts = {c: {"answers": len(v), "draws_out": sum(x < -SAME_CM for x in v), "pushes_in": sum(x > SAME_CM for x in v),
                  "no_difference": sum(abs(x) <= SAME_CM for x in v), "mean_change_um": round(statistics.mean(v) * 1e4, 2)}
              for c, v in sorted(groups.items())}
    pushes = per_moment([r for r in scored if not r["in_run"]], lambda r: float(r["change_cm"] > SAME_CM))
    tests = {f"{a} vs {b}": paired(pushes[a], pushes[b]) for a, b in (
        ("board/original", "grip/original"), ("load/original", "grip/original"), ("pose/original", "grip/original"),
        ("board/original/scrambled", "board/original"), ("load/original/scrambled", "load/original"),
        ("board/goal-free", "board/original"), ("load/goal-free", "load/original"), ("grip/goal-free", "grip/original"),
        ("board/reworded-a", "grip/reworded-a"), ("board/reworded-b", "grip/reworded-b"),
        ("load/reworded-a", "grip/reworded-a"), ("load/reworded-b", "grip/reworded-b"))
        if a in pushes and b in pushes}
    return {"moments": len(dead), "faithful_moments": faithful, "same_within_cm": SAME_CM,
            "measure": "short crossbar's depth past the first slit after one second, minus its depth had the ant held "
                       "on; pushes_in = deeper by more than 1 micrometre",
            "counts": counts, "paired_pushes_in_share": tests}


def analyse(out: Path) -> dict[str, Any]:
    """Count every condition, run the paired tests and the re-scoring, and write ``summary.json``."""
    _, by_id = plan()
    board = CONDITIONS["small, with skirt"][0]
    rows = _rows(out)
    unread = sum(1 for r in rows if r["probe"] != "native" and (not r["ok"] or r["action"] is None))
    base_rows = [r for r in rows if r["probe"] != "P5"]
    grip_rows = [r for r in rows if r["probe"] == "P5"]

    def hold(r: dict[str, Any]) -> float:
        return float(not r["action"] or r["action"][0] == "hold")

    def toward(r: dict[str, Any]) -> float:
        return float(toward_opening(by_id[r["moment"]]["sense"], r["action"], board) is True)

    def kinds(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        k = {x: sum(1 for r in rs if (r["action"] or ["none"])[0] == x) for x in ("pull", "hold", "let_go", "none")}
        return {"answers": n, **k, "hold_share": round(k["hold"] / n, 3) if n else None}

    table: dict[str, Any] = {}
    for r in base_rows:
        table.setdefault(condition(r), {}).setdefault(r["situation"], []).append(r)
    counts = {c: {s: kinds(rs) | {"toward_opening": int(sum(toward(r) for r in rs))} for s, rs in sorted(by_s.items())}
              | {"all": kinds([r for rs in by_s.values() for r in rs])}
              for c, by_s in sorted(table.items())}
    holds, towards = per_moment(base_rows, hold), per_moment(base_rows, toward)
    gaps = {}
    for wording in ("original", "reworded-a", "reworded-b", "goal-free"):
        for wide in ("load", "board"):
            a, b = holds.get(f"{wide}/{wording}"), holds.get(f"grip/{wording}")
            if a and b:
                gaps[f"hold: {wide} - grip, {wording}"] = paired(a, b)
    tests = {
        "P1": {f"hold: {a} - {b}": paired(holds[f"{a}/original"], holds[f"{b}/original"])
               for a, b in (("pose", "grip"), ("load", "grip"), ("board", "grip"), ("load", "pose"), ("board", "load"))}
              | {f"toward opening: {a} - grip": paired(towards[f"{a}/original"], towards["grip/original"])
                 for a in ("pose", "load", "board")},
        "P2": {f"hold: {v} scrambled - {v} true": paired(holds[f"{v}/original/scrambled"], holds[f"{v}/original"])
               for v in ("load", "board")}
              | {f"hold: {v} scrambled - grip": paired(holds[f"{v}/original/scrambled"], holds["grip/original"])
                 for v in ("load", "board")}
              | {f"toward opening: {v} scrambled - {v} true": paired(towards[f"{v}/original/scrambled"],
                                                                     towards[f"{v}/original"])
                 for v in ("load", "board")},
        "P3_and_P4_gaps": gaps,
        "P4": {f"{m}: {v} goal-free - {v} original": paired((holds if m == "hold" else towards)[f"{v}/goal-free"],
                                                            (holds if m == "hold" else towards)[f"{v}/original"])
               for v in ("grip", "load", "board") for m in ("hold", "toward opening")},
    }
    grip_moments = {m: by_id[m] for m in {r["moment"] for r in grip_rows}}
    in_run = {m: float(v["action"][0] == "hold") for m, v in grip_moments.items()}
    g_holds = per_moment(grip_rows, hold)
    p5 = {"counts": {w: kinds([r for r in grip_rows if r["wording"] == w])
                     for w in ("original", "reworded-a", "reworded-b", "goal-free")},
          "in_run": {"answers": len(in_run), "hold": int(sum(in_run.values()))},
          "tests": {f"hold: {w} - original": paired(g_holds[f"grip/{w}"], g_holds["grip/original"])
                    for w in ("reworded-a", "reworded-b", "goal-free")}
          | {"hold: original replay - in the run": paired(g_holds["grip/original"], in_run)}}
    summary = {"model": MODEL, "thinking": "disabled", "repeats": REPEATS, "spent_usd": round(spent_so_far(out), 6),
               "calls": sum(1 for r in rows if r["probe"] != "native"), "unreadable_or_failed": unread,
               "native_answers_from": str(STEP8 / "probe/calls.jsonl"),
               "sign_test": "exact two-sided binomial sign test over moments, ties dropped; mean_diff is the mean "
                            "over moments of the per-moment share difference (3 answers per moment and condition)",
               "counts": counts, "tests": tests, "P5": p5, "R": rescore(base_rows, by_id)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    """Plan, smoke, run or analyse the robustness probe."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("step", choices=("plan", "smoke", "go", "analyse"))
    parser.add_argument("--stop-usd", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    questions, by_id = plan()
    if args.step == "plan":
        args.out.mkdir(parents=True, exist_ok=True)
        estimate = len(questions) * MEASURED_USD
        worst_all = sum(worst(*render(q, by_id)) for q in questions)
        counts = {p: sum(q["probe"] == p for q in questions) for p in ("P1", "P2", "P3", "P4", "P5")}
        native_ok = sum(message(m["sense"], m["vision"], "original", *CONDITIONS["small, with skirt"][:2]) == m["prompt"]
                        for m in by_id.values())
        code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent.parent).stdout.strip()
        (args.out / "plan.json").write_text(json.dumps({
            "piano_movers": code, "model": MODEL, "thinking": {"type": "disabled"}, "max_tokens": MAX_TOKENS,
            "price_per_million": PRICE, "repeats": REPEATS, "stop_usd": args.stop_usd, "questions": counts,
            "estimate_usd": round(estimate, 4), "worst_case_usd": round(worst_all, 4),
            "moments": list(by_id.values()), "scramble_seed": 11, "grip_moment_seed": 8}, indent=1))
        print(f"{len(questions)} calls {counts}; estimate ${estimate:.3f}; worst case ${worst_all:.2f}; "
              f"moments re-drawn exactly as recorded: {native_ok} of {len(by_id)}")
        return 0
    if args.step == "smoke":
        chosen = smoke_questions(questions)
        state = ask_all(args.out, chosen, by_id, "smoke-calls.jsonl", args.stop_usd, args.workers)
        rows = [json.loads(x) for x in (args.out / "smoke-calls.jsonl").read_text().splitlines() if x.strip()]
        verdict = []
        for probe in ("P1", "P2", "P3", "P4", "P5"):
            mine = [r for r in rows if r["probe"] == probe]
            mean = statistics.mean(r["usd"] for r in mine)
            bad = sum(1 for r in mine if not r["ok"] or r["action"] is None)
            verdict.append({"probe": probe, "calls": len(mine), "mean_usd": round(mean, 7), "unreadable_or_failed": bad,
                            "too_dear": mean > TOO_DEAR * MEASURED_USD})
        passed = all(not v["too_dear"] and v["unreadable_or_failed"] == 0 for v in verdict) and not state["stopped"]
        result = {"passed": passed, "limit_usd_per_call": TOO_DEAR * MEASURED_USD, "by_probe": verdict, **state}
        (args.out / "smoke.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0 if passed else 4
    if args.step == "go":
        smoke = json.loads((args.out / "smoke.json").read_text())
        if not smoke["passed"]:
            raise SystemExit("the smoke did not pass; not running")
        done = set()
        if (args.out / "calls.jsonl").exists():
            done = {key(json.loads(x)) for x in (args.out / "calls.jsonl").read_text().splitlines() if x.strip()}
        todo = [q for q in questions if key(q) not in done]
        state = ask_all(args.out, todo, by_id, "calls.jsonl", args.stop_usd, args.workers)
        print(json.dumps(state | {"spent_usd": round(spent_so_far(args.out), 4)}, indent=2))
        return 0 if not state["stopped"] else 5
    summary = analyse(args.out)
    print(json.dumps({k: summary[k] for k in ("spent_usd", "calls", "unreadable_or_failed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
