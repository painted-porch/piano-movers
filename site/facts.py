"""
Every number the piano-movers pages show, read from the run records.

``gather`` walks the run folders under ``~/marcus-experiments/piano-movers``
and returns one dictionary that the story page, the record page and the share
card are rendered from, so that no number on a page is typed by hand. The few
facts that no record holds (why a run was stopped by hand) are named in
``STOPPED`` with the notebook entry that records them.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

RUNS = Path.home() / "marcus-experiments/piano-movers"
#: The counted comparisons are judged at this turn as well as at 900, as agreed before the baselines (M-0098).
JUDGE_TURN = 620
DEAD_END = "b"

#: Runs that ended without a result file, and why, as the notebook records it.
STOPPED = {
    "step7/ai-small-seed1": "stopped by hand in the dead end",
    "step7/ai-nothink-board-seed1": "stopped by hand in the dead end",
    "step7/ai-vision-grip-seed1": "stopped: answers cut off",
    "step7/ai-vision-load-seed1": "stopped: answers cut off",
    "step7/ai-vision-board-seed1": "stopped: answers cut off",
    "step11/base-rule-large-seed1": "stopped at turn 200, as decided",
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file, skipping blank lines."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_run(folder: Path, stopped: str | None = None) -> dict[str, Any]:
    """
    Read one run folder into the facts the pages use.

    Parameters
    ----------
    folder : Path
        The run folder, holding ``config.json`` and ``turns.jsonl`` and, once
        it ended normally, ``results.json``.
    stopped : str, optional
        Why the run ended, for a run that has no result file.

    Returns
    -------
    dict[str, Any]
        ``name``, ``config``, ``outcome`` ("solved", "spending limit",
        "turn limit", ``stopped`` or "running"), ``turns``, ``spent``,
        ``cap``, ``dead_end_turns`` and ``states`` (the state of each turn).
    """
    config = json.loads((folder / "config.json").read_text())
    rows = _jsonl(folder / "turns.jsonl")
    result_file = folder / "results.json"
    result = json.loads(result_file.read_text()) if result_file.exists() and result_file.stat().st_size > 2 else None
    spend_file = folder / "spend.json"
    if result is not None:
        why = str(result["stopped_by"])
        outcome = ("solved" if why == "solved" else "spending limit" if why.startswith("spending cap")
                   else "turn limit" if why == "max turns" else why)
        turns, spent = int(result["turns"]), float(result.get("spent_usd") or 0.0)
    else:
        outcome = stopped or "running"
        turns = len(rows)
        spent = (float(json.loads(spend_file.read_text())["spent_usd"]) if spend_file.exists()
                 else float(rows[-1].get("spent", 0.0)) if rows else 0.0)
    states = [r.get("state") for r in rows]
    return {"name": folder.name, "folder": folder, "config": config, "outcome": outcome, "turns": turns,
            "spent": spent, "cap": float(config.get("cap_usd") or 0.0),
            "dead_end_turns": sum(s == DEAD_END for s in states), "states": states, "rows": rows}


def solved_by(run: dict[str, Any], turn: int) -> bool:
    """
    Say whether a run had carried the load out by a given turn.

    Parameters
    ----------
    run : dict[str, Any]
        A run from :func:`read_run`.
    turn : int
        The turn it is judged at.

    Returns
    -------
    bool
        True when it solved on or before ``turn``.
    """
    return bool(run["outcome"] == "solved" and run["turns"] <= turn)


def actions(folder: Path, state: str | None = None) -> dict[str, int]:
    """
    Count what a model colony's ants chose.

    Parameters
    ----------
    folder : Path
        A model run's folder, holding ``brain-calls.jsonl``.
    state : str, optional
        Count only answers given while the load was in this state, which is
        the state recorded for the turn before the answer's turn.

    Returns
    -------
    dict[str, int]
        ``pull``, ``hold`` and ``let_go`` counts, and ``answers``, their sum.
        An answer that could not be read counts as a hold, as the colony
        applied it.
    """
    before = {r["turn"]: r.get("state") for r in _jsonl(folder / "turns.jsonl")}
    counts = {"pull": 0, "hold": 0, "let_go": 0}
    for call in _jsonl(folder / "brain-calls.jsonl"):
        if state is not None and before.get(call["turn"] - 1) != state:
            continue
        action = call.get("action")
        kind = action[0] if isinstance(action, list) and action else "hold"
        counts[kind if kind in counts else "hold"] += 1
    return {**counts, "answers": sum(counts.values())}


def call_times(folder: Path, tool: str) -> dict[str, Any]:
    """
    Return the median time of one kind of MCP call early and late in a run.

    Parameters
    ----------
    folder : Path
        A run folder holding ``calls.jsonl``, one line per call with its
        ``tool``, its time ``ms`` and whether it succeeded (``ok``).
    tool : str
        The tool whose calls are timed.

    Returns
    -------
    dict[str, Any]
        ``first`` and ``last``: the median time in milliseconds over the first
        and the last quarter of that tool's calls, in the order they were
        made; ``calls``: how many there were; ``failed``: how many did not
        succeed.
    """
    rows = [c for c in _jsonl(folder / "calls.jsonl") if c["tool"] == tool]
    quarter = max(1, len(rows) // 4)
    ms = [float(c["ms"]) for c in rows]
    return {"first": statistics.median(ms[:quarter]), "last": statistics.median(ms[-quarter:]),
            "calls": len(rows), "failed": sum(1 for c in rows if not c.get("ok", False))}


def turn_blocks(rows: list[dict[str, Any]], size: int = 50) -> list[dict[str, Any]]:
    """
    Summarise a run's turns in consecutive blocks, by their middle values.

    Single turns vary a lot in how long they take, so a block's median says
    more about the trend than any one turn does.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        The run's turns in order, each with ``turn``, ``holders`` and ``wall_seconds``.
    size : int
        Turns per block; a shorter last block is kept.

    Returns
    -------
    list[dict[str, Any]]
        One dict per block: ``first`` and ``last`` turn, and the median
        ``holders`` and ``seconds`` (wall time to play one turn).
    """
    return [{"first": block[0]["turn"], "last": block[-1]["turn"],
             "holders": statistics.median(r["holders"] for r in block),
             "seconds": statistics.median(r["wall_seconds"] for r in block)}
            for block in (rows[i:i + size] for i in range(0, len(rows), size))]


def fisher_greater(a: int, n_a: int, b: int, n_b: int) -> float:
    """
    One-sided Fisher exact test that group A solves more often than group B.

    Parameters
    ----------
    a, n_a : int
        Group A's solved runs and its runs.
    b, n_b : int
        Group B's solved runs and its runs.

    Returns
    -------
    float
        The chance, with the totals fixed, of A having ``a`` or more of the
        solved runs.
    """
    solved, total = a + b, n_a + n_b
    return sum(math.comb(n_a, k) * math.comb(n_b, solved - k) for k in range(a, min(n_a, solved) + 1)
               if 0 <= solved - k <= n_b) / math.comb(total, solved)


def _group(pattern: str, seeds: range) -> list[dict[str, Any]]:
    """Read the runs ``pattern.format(seed)`` for each seed, in seed order."""
    return [read_run(RUNS / pattern.format(seed), STOPPED.get(pattern.format(seed))) for seed in seeds]


def _summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Count a group's solutions at the judging turn and at its end, with turns and spend."""
    solved = [r["turns"] for r in runs if r["outcome"] == "solved"]
    return {"runs": runs, "n": len(runs), "solved": len(solved),
            "solved_by_judge": sum(solved_by(r, JUDGE_TURN) for r in runs),
            "solved_turns": sorted(solved), "median_turns": statistics.median(solved) if solved else None,
            "spent": sum(r["spent"] for r in runs),
            "dead_end_turns": [r["dead_end_turns"] for r in runs]}


def _probe() -> dict[str, Any]:
    """Read the simulator's scores for the dead-end answers of every brain asked."""
    data = json.loads((RUNS / "step8/rescore-all.json").read_text())
    names = {"Haiku 5.5, thinking off": "Haiku 5.5, thinking off", "Haiku 5.5, thinking on": "Haiku 5.5, thinking on",
             "Sonnet 5.5, thinking off": "Sonnet 5.5, thinking off", "Sonnet 5.5, thinking on": "Sonnet 5.5, thinking on",
             "Opus 5.5, thinking (default effort)": "Opus 5.5", "Fable 5.2, thinking (default effort)": "Fable 5.2"}
    rows: dict[str, dict[str, Any]] = {}
    for score in data["scores"]:
        if score["brain"] not in names:
            continue
        row = rows.setdefault(names[score["brain"]], {"brain": names[score["brain"]], "answers": 0, "draws_out": 0,
                                                      "pushes_in": 0, "no_difference": 0, "by_vision": {}})
        for key in ("answers", "draws_out", "pushes_in", "no_difference"):
            row[key] += score[key]
        row["by_vision"][score["vision"]] = {k: score[k] for k in ("answers", "draws_out", "pushes_in")}
    calls = {name: _jsonl(RUNS / f"step8/{name}/calls.jsonl") for name in ("probe", "probe-opus-fable")}
    return {"rows": [rows[n] for n in names.values()], "moments": data["moments"],
            "faithful": data["faithful_moments"],
            "spent": sum(c.get("usd", 0.0) for cs in calls.values() for c in cs),
            "calls": sum(len(cs) for cs in calls.values())}


def _cost_lines() -> list[dict[str, Any]]:
    """Every paid thing on the record, with what it cost, in the order it was done."""
    def calls_usd(pattern: str) -> tuple[float, int]:
        rows = [r for f in sorted(RUNS.glob(pattern)) for r in _jsonl(f)]
        return sum(r.get("usd", 0.0) for r in rows), len(rows)

    lines = []
    for label, pattern in (("Single questions to Sonnet 5.5 (step 6)", "step6-probe/*.jsonl"),
                           ("The same questions, shorter instructions", "step6b-probe-short/*.jsonl"),
                           ("The stuck-moment probe: Haiku and Sonnet", "step8/probe/calls.jsonl"),
                           ("The stuck-moment probe: Opus and Fable", "step8/probe-opus-fable/calls.jsonl"),
                           ("Robustness probe: what is shown, and other wordings",
                            "robustness-20261211/probes/*calls.jsonl")):
        usd, n = calls_usd(pattern)
        lines.append({"what": label, "usd": usd, "calls": n})
    return lines


def _large() -> dict[str, Any] | None:
    """The large-load rule run's turn times, if it has begun."""
    folder = RUNS / "step11/base-rule-large-seed1"
    if not (folder / "turns.jsonl").exists():
        return None
    done = len((folder / "turns.jsonl").read_text().splitlines()) >= 200
    run = read_run(folder, STOPPED["step11/base-rule-large-seed1"] if done else None)
    rows = run["rows"]
    return {"run": run, "curve": turn_blocks(rows),
            "hours": sum(r["wall_seconds"] for r in rows) / 3600, "agents": run["config"]["agents"],
            "reads": call_times(folder, "query_project_history") if (folder / "calls.jsonl").exists() else None}


#: The robustness work of 11 December 2026 (M-0156 to M-0184): free rule-colony sweep, single-decision probes, and
#: colonies given the same instructions in other words.
ROBUST = RUNS / "robustness-20261211"


def hold_share(runs: list[dict[str, Any]]) -> float:
    """
    Return the share of a model colony group's answers that held on, over every answer of every run.

    Parameters
    ----------
    runs : list[dict[str, Any]]
        Runs from :func:`read_run`, each with ``brain-calls.jsonl``.

    Returns
    -------
    float
    """
    counts = [actions(r["folder"]) for r in runs]
    return sum(c["hold"] for c in counts) / sum(c["answers"] for c in counts)


def _robust() -> dict[str, Any]:
    """The robustness findings the story quotes: probe gaps, rule colonies made to hold, and their costs."""
    probe = json.loads((ROBUST / "probes/summary.json").read_text())
    gaps = probe["tests"]["P3_and_P4_gaps"]
    sweep = {a["arm"]: a for a in json.loads((ROBUST / "free-sweep/summary.json").read_text())["arms"]}
    return {
        "load_minus_grip": gaps["hold: load - grip, original"]["mean_diff"],
        "scrambled_minus_grip": probe["tests"]["P2"]["hold: load scrambled - grip"]["mean_diff"],
        "reworded_gaps": [gaps["hold: load - grip, reworded-a"]["mean_diff"],
                          gaps["hold: load - grip, reworded-b"]["mean_diff"]],
        "probe_calls": probe["calls"], "probe_spent": probe["spent_usd"],
        "rule": sweep["rule"], "held": sweep["hold+75"],
    }


def gather(publish: bool = False) -> dict[str, Any]:
    """
    Read every record the pages draw on.

    Parameters
    ----------
    publish : bool
        For the published pages: leave out any thinking run still going, so
        that no page shows an unfinished result; it is added when it ends.

    Returns
    -------
    dict[str, Any]
        Groups of runs with their counts (``rule``, ``chance``, ``grip``,
        ``load``, ``board``, ``dice``, ``hold``, ``think``, ``sonnet``,
        ``checks``), the probe's scores, the large-load run, the tests
        between groups, the ants' choices, and every cost.
    """
    seeds5, seeds3 = range(1, 6), range(1, 4)
    facts: dict[str, Any] = {
        "judge_turn": JUDGE_TURN,
        "rule": _summary(_group("step9/base-rule-seed{}", seeds5)),
        "chance": _summary(_group("step9/base-dice-seed{}", seeds5)),
        "grip": _summary(_group("step7/haiku-grip-seed{}", seeds5)),
        "load": _summary(_group("step7/haiku-load-seed{}", seeds5)),
        "board": _summary(_group("step7/haiku-board-seed{}", seeds5)),
        "dice": _summary(_group("step8/mix-dice-load-seed{}", seeds3) + _group("step8/mix-dice-board-seed{}", seeds3)),
        "hold": _summary(_group("step8/mix-hold-load-seed{}", seeds3) + _group("step8/mix-hold-board-seed{}", seeds3)),
    }
    facts["reworded"] = {v: _summary(_group(f"robustness-20261211/c2/{v}-reworded-b-seed{{}}", seeds3))
                         for v in ("grip", "load")}
    facts["holding"] = {"grip": hold_share(facts["grip"]["runs"]), "load": hold_share(facts["load"]["runs"]),
                        "grip_reworded": hold_share(facts["reworded"]["grip"]["runs"]),
                        "load_reworded": hold_share(facts["reworded"]["load"]["runs"])}
    facts["robust"] = _robust()
    facts["think"] = {v: read_run(RUNS / f"step10/think-{v}-seed1") for v in ("grip", "load", "board")}
    if publish:
        facts["think"] = {v: r for v, r in facts["think"].items() if r["outcome"] != "running"}
    facts["sonnet"] = [read_run(RUNS / f"step7/{name}", STOPPED.get(f"step7/{name}")) for name in
                       ("ai-small-seed1", "ai-vision-grip-seed1", "ai-vision-load-seed1", "ai-vision-board-seed1",
                        "ai-nothink-grip-seed1", "ai-nothink-load-seed1", "ai-nothink-board-seed1")]
    facts["checks"] = [read_run(RUNS / p) for p in
                       ("step7/rule-check", "step7/rule-check-board-vision", "step7/haiku-checks/paid-check",
                        "step8/smoke-mix-dice", "step8/smoke-mix-hold", "step9/smoke-dice", "step11/smoke-rule-large")]
    facts["probe"] = _probe()
    facts["large"] = _large()
    j = JUDGE_TURN
    s = {k: facts[k]["solved_by_judge"] for k in ("rule", "chance", "grip", "load", "board")}
    facts["tests"] = {
        "rule_vs_chance": fisher_greater(s["rule"], 5, s["chance"], 5),
        "grip_vs_chance": fisher_greater(s["grip"], 5, s["chance"], 5),
        "rule_vs_load": fisher_greater(s["rule"], 5, s["load"], 5),
        "rule_vs_board": fisher_greater(s["rule"], 5, s["board"], 5),
        "dice_vs_hold": fisher_greater(facts["dice"]["solved"], 6, facts["hold"]["solved"], 6),
        "judged_at": j,
    }
    off = {v: [actions(r["folder"]) for r in facts[v]["runs"]] for v in ("grip", "load", "board")}
    stuck = [actions(r["folder"], state=DEAD_END) for r in facts["load"]["runs"] + facts["board"]["runs"]]
    facts["choices"] = {
        "dead_end_hold": sum(a["hold"] for a in stuck), "dead_end_answers": sum(a["answers"] for a in stuck),
        "grip_off_seed1": off["grip"][0], "load_off_seed1": off["load"][0], "board_off_seed1": off["board"][0],
        "think": {v: actions(r["folder"]) for v, r in facts["think"].items()
                  if (r["folder"] / "brain-calls.jsonl").exists()},
    }
    colony_spend = sum(r["spent"] for k in ("grip", "load", "board", "dice", "hold") for r in facts[k]["runs"])
    colony_spend += sum(r["spent"] for r in facts["think"].values())
    colony_spend += sum(r["spent"] for v in ("grip", "load") for r in facts["reworded"][v]["runs"])
    colony_spend += sum(r["spent"] for r in facts["sonnet"]) + sum(r["spent"] for r in facts["checks"])
    facts["costs"] = {"colonies": colony_spend, "questions": _cost_lines()}
    facts["costs"]["total"] = colony_spend + sum(line["usd"] for line in facts["costs"]["questions"])
    return facts
