"""
Join a past run's action marks to the reasons in its call log, without changing either.

Runs made before each ant's reason went on the board (piano-movers PR #4,
marcus #1109) keep every action in the kernel's ``data/marcus.db`` with its
``why`` empty ("Not specified"), and each model ant's reason only in the
runner's ``brain-calls.jsonl``. This reads both, read-only (SQLite's immutable
mode), and returns every action mark beside the reason the ant gave for it,
matched by aligning the call log's rounds with the board's turns. The two files are fingerprinted before and after so a
caller can show they did not change.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from piano_movers.ant_brain import answer_reason
from piano_movers.board import ACT_PREFIX


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _calls(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Return each ant's call per turn; a later call for the same ant and turn replaces an earlier one."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            call = json.loads(line)
            out[(str(call["agent"]), int(call["turn"]))] = call
    return out


def _same_action(call: dict[str, Any], mark: dict[str, Any]) -> bool:
    """Whether a call's chosen action is the action a mark records."""
    action = call.get("action")
    if not isinstance(action, list) or not action:
        return False
    angle = float(action[1]) if len(action) > 1 and action[1] is not None else 0.0
    return str(action[0]) == str(mark["kind"]) and round(angle, 3) == round(float(mark["angle_deg"]), 3)


def join_run(run: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Join one run's action marks to their reasons.

    Parameters
    ----------
    run : Path
        A run folder holding ``data/marcus.db`` and ``brain-calls.jsonl``.

    Returns
    -------
    tuple[list[dict[str, Any]], dict[str, Any]]
        The marks in board order, each with ``decision_id``, ``timestamp``, ``subject``, ``agent``, ``turn``,
        ``kind``, ``angle_deg``, ``reason`` (empty when no call matched), ``source`` ("model call" or "no model
        call"), ``call_turn``, and the call's ``model`` and full ``answer``; and a summary with the counts, the files'
        SHA-256 before and after, and ``files_unchanged``.
    """
    db, log = run / "data" / "marcus.db", run / "brain-calls.jsonl"
    before = {"marcus.db": _sha256(db), "brain-calls.jsonl": _sha256(log)}
    calls = _calls(log)
    connection = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    try:
        stored = [json.loads(data) for (data,) in connection.execute(
            "select data from persistence where collection = 'decisions' order by stored_at, key")]
    finally:
        connection.close()
    marks = []
    for opinion in stored:
        what = str(opinion.get("what") or "")
        if what.startswith(ACT_PREFIX):
            marks.append((opinion, json.loads(what.removeprefix(ACT_PREFIX))))
    # The model brain numbers its own rounds and is asked only when some ant holds the load; the board numbers
    # every world turn. So the call log's turns can lag the board's. Each round in which some call chose an action
    # posted its marks on exactly one board turn, in order, so the k-th such round pairs with the k-th board turn
    # that holds a model ant's mark. A mark takes a reason only from its own ant's call in the paired round, and
    # only when that call chose the same action.
    model_agents = {agent for agent, _ in calls}
    rounds: dict[int, dict[str, dict[str, Any]]] = {}
    for (agent, turn), call in calls.items():
        rounds.setdefault(turn, {})[agent] = call
    acting_rounds = sorted(r for r, by_agent in rounds.items() if any(c.get("action") for c in by_agent.values()))
    model_turns = sorted({int(m["turn"]) for _, m in marks if str(m["agent"]) in model_agents})
    paired_round = dict(zip(model_turns, acting_rounds))
    turns_disagreeing = 0
    by_turn: dict[int, list[int]] = {}
    for n, (_, mark) in enumerate(marks):
        by_turn.setdefault(int(mark["turn"]), []).append(n)
    chosen: dict[int, dict[str, Any]] = {}
    used: set[tuple[str, int]] = set()
    for turn, round_ in paired_round.items():
        disagreed = 0
        for n in by_turn.get(turn, []):
            mark = marks[n][1]
            in_round = rounds[round_].get(str(mark["agent"]))
            if in_round is not None and _same_action(in_round, mark):
                chosen[n] = in_round
                used.add((str(mark["agent"]), round_))
            elif str(mark["agent"]) in model_agents:
                disagreed += 1
        turns_disagreeing += disagreed > 0
    rows: list[dict[str, Any]] = []
    for n, (opinion, mark) in enumerate(marks):
        found = chosen.get(n)
        rows.append({"decision_id": opinion.get("decision_id"), "timestamp": opinion.get("timestamp"),
                     "subject": opinion.get("subject"), "agent": str(mark["agent"]), "turn": int(mark["turn"]),
                     "kind": mark["kind"], "angle_deg": mark["angle_deg"],
                     "reason": answer_reason(str(found.get("answer") or "")) if found else "",
                     "source": "model call" if found else "no model call",
                     "call_turn": int(found["turn"]) if found else None,
                     "model": found.get("model") if found else None,
                     "answer": found.get("answer") if found else None})
    matched = used
    rows.sort(key=lambda r: (str(r["timestamp"]), str(r["decision_id"])))
    after = {"marcus.db": _sha256(db), "brain-calls.jsonl": _sha256(log)}
    acted = {k for k, c in calls.items() if c.get("action")}
    summary = {"run": str(run), "marks": len(rows), "marks_with_reason": sum(1 for r in rows if r["reason"]),
               "acting_rounds": len(acting_rounds), "board_turns_with_model_marks": len(model_turns),
               "turns_disagreeing": turns_disagreeing,
               "marks_without_call": sum(1 for r in rows if r["source"] == "no model call"),
               "calls": len(calls), "calls_with_an_action": len(acted),
               "calls_with_an_action_but_no_mark": len(acted - matched),
               "sha256_before": before, "sha256_after": after, "files_unchanged": before == after}
    return rows, summary
