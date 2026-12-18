"""
Join a past run's action marks to the reasons in its call log, without changing either.

Runs made before each ant's reason went on the board (piano-movers PR #4,
marcus #1109) keep every action in the kernel's ``data/marcus.db`` with its
``why`` empty ("Not specified"), and each model ant's reason only in the
runner's ``brain-calls.jsonl``. This reads both, read-only (SQLite's immutable
mode), and returns every action mark beside the reason the ant gave for it,
matched by ant and turn. The two files are fingerprinted before and after so a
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
        call"), ``matched_by`` ("turn", "order" or none), ``call_turn``, and the call's ``model`` and full
        ``answer``; and a summary with the counts, the files'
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
    # Match by ant and turn where the call chose the same action; some early runs numbered turns differently in
    # the call log, so whatever is left is matched in order, ant by ant, again only where the actions agree.
    paired: dict[int, tuple[tuple[str, int], str]] = {}
    used: set[tuple[str, int]] = set()
    for n, (_, mark) in enumerate(marks):
        key = (str(mark["agent"]), int(mark["turn"]))
        call = calls.get(key)
        if call is not None and _same_action(call, mark):
            paired[n] = (key, "turn")
            used.add(key)
    left_calls: dict[str, list[tuple[str, int]]] = {}
    for key in sorted(calls, key=lambda k: (k[0], k[1])):
        if key not in used and calls[key].get("action"):
            left_calls.setdefault(key[0], []).append(key)
    nxt: dict[str, int] = {}
    for n, (_, mark) in sorted(enumerate(marks), key=lambda item: (str(item[1][1]["agent"]), int(item[1][1]["turn"]))):
        agent = str(mark["agent"])
        if n in paired or agent not in left_calls:
            continue
        queue, i = left_calls[agent], nxt.get(agent, 0)
        if i < len(queue) and _same_action(calls[queue[i]], mark):
            paired[n] = (queue[i], "order")
            used.add(queue[i])
            nxt[agent] = i + 1
    rows: list[dict[str, Any]] = []
    for n, (opinion, mark) in enumerate(marks):
        match = paired.get(n)
        call = calls[match[0]] if match else None
        rows.append({"decision_id": opinion.get("decision_id"), "timestamp": opinion.get("timestamp"),
                     "subject": opinion.get("subject"), "agent": str(mark["agent"]), "turn": int(mark["turn"]),
                     "kind": mark["kind"], "angle_deg": mark["angle_deg"],
                     "reason": answer_reason(str(call.get("answer") or "")) if call else "",
                     "source": "model call" if call else "no model call",
                     "matched_by": match[1] if match else None,
                     "call_turn": match[0][1] if match else None,
                     "model": call.get("model") if call else None,
                     "answer": call.get("answer") if call else None})
    matched = used
    rows.sort(key=lambda r: (str(r["timestamp"]), str(r["decision_id"])))
    after = {"marcus.db": _sha256(db), "brain-calls.jsonl": _sha256(log)}
    acted = {k for k, c in calls.items() if c.get("action")}
    summary = {"run": str(run), "marks": len(rows), "marks_with_reason": sum(1 for r in rows if r["reason"]),
               "matched_by_turn": sum(1 for r in rows if r["matched_by"] == "turn"),
               "matched_by_order": sum(1 for r in rows if r["matched_by"] == "order"),
               "marks_without_call": sum(1 for r in rows if r["source"] == "no model call"),
               "calls": len(calls), "calls_with_an_action": len(acted),
               "calls_with_an_action_but_no_mark": len(acted - matched),
               "sha256_before": before, "sha256_after": after, "files_unchanged": before == after}
    return rows, summary
