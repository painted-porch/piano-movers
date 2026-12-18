"""
Unit tests for joining past runs' action marks to the reasons in their call logs.

Runs made before the reason went on the board keep each ant's action in the
kernel's ``marcus.db`` and its reason only in ``brain-calls.jsonl``. The join
reads both, read-only, and writes each mark beside its reason, without
changing either file.
"""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from piano_movers.join_reasons import join_run

pytestmark = pytest.mark.unit


def make_run(folder: Path) -> Path:
    """Write a run folder with two action marks on its board and one model call."""
    (folder / "data").mkdir(parents=True)
    db = sqlite3.connect(folder / "data" / "marcus.db")
    db.execute("create table persistence (collection text, key text, data text, stored_at text)")
    for n, (agent, turn, kind) in enumerate([("ant-001", 1, "pull"), ("ant-002", 1, "hold")]):
        what = "act " + json.dumps({"agent": agent, "turn": turn, "kind": kind, "angle_deg": 11.0 if kind == "pull" else 0.0})
        data = {"decision_id": f"dec_{n}", "agent_id": agent, "timestamp": f"2026-12-09T19:46:5{n}", "what": what,
                "why": "Not specified", "subject": f"act.{n}"}
        db.execute("insert into persistence values ('decisions', ?, ?, '')", (f"dec_{n}", json.dumps(data)))
    db.execute("insert into persistence values ('events', 'e1', '{}', '')")
    db.commit()
    db.close()
    call = {"turn": 1, "agent": "ant-001", "model": "claude-haiku-5-5", "ok": True,
            "answer": "The opening is at +11 degrees, so I'll pull that way.\nACTION: PULL 11", "action": ["pull", 11.0]}
    (folder / "brain-calls.jsonl").write_text(json.dumps(call) + "\n")
    return folder


class TestJoinRun:
    """Test suite for joining one run."""

    def test_a_models_mark_gets_its_reason(self, tmp_path: Path) -> None:
        """The model ant's mark is joined to the reason from its call."""
        rows, _ = join_run(make_run(tmp_path / "run"))
        mark = next(r for r in rows if r["agent"] == "ant-001")
        assert mark["reason"] == "The opening is at +11 degrees, so I'll pull that way."

    def test_a_mark_with_no_call_is_counted_not_invented(self, tmp_path: Path) -> None:
        """A mark whose ant made no model call (a rule ant) keeps an empty reason and is counted."""
        rows, summary = join_run(make_run(tmp_path / "run"))
        rule = next(r for r in rows if r["agent"] == "ant-002")
        assert (rule["reason"], rule["source"], summary["marks_without_call"]) == ("", "no model call", 1)

    def test_the_run_files_are_unchanged(self, tmp_path: Path) -> None:
        """The board and the call log are byte-for-byte the same after the join."""
        run = make_run(tmp_path / "run")
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (run / "data" / "marcus.db", run / "brain-calls.jsonl")}
        _, summary = join_run(run)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (run / "data" / "marcus.db", run / "brain-calls.jsonl")}
        assert before == after and summary["files_unchanged"] is True


def make_drifted_run(folder: Path) -> Path:
    """Write a run whose call log numbers turns differently from the board, as some early runs did."""
    (folder / "data").mkdir(parents=True)
    db = sqlite3.connect(folder / "data" / "marcus.db")
    db.execute("create table persistence (collection text, key text, data text, stored_at text)")
    for n, (turn, kind, angle) in enumerate([(5, "pull", 11.0), (9, "hold", 0.0)]):
        what = "act " + json.dumps({"agent": "ant-001", "turn": turn, "kind": kind, "angle_deg": angle})
        db.execute("insert into persistence values ('decisions', ?, ?, '')",
                   (f"dec_{n}", json.dumps({"decision_id": f"dec_{n}", "timestamp": f"t{n}", "what": what})))
    db.commit()
    db.close()
    calls = [{"turn": 4, "agent": "ant-001", "answer": "Pull toward the gap.\nACTION: PULL 11", "action": ["pull", 11.0]},
             {"turn": 7, "agent": "ant-001", "answer": "Wait for the load.\nACTION: HOLD", "action": ["hold", 0.0]}]
    (folder / "brain-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    return folder


class TestJoinByOrder:
    """Test suite for runs whose call log and board number turns differently."""

    def test_marks_are_matched_in_order_when_turns_disagree(self, tmp_path: Path) -> None:
        """Each ant's k-th mark takes its k-th call that chose an action."""
        rows, summary = join_run(make_drifted_run(tmp_path / "run"))
        assert [r["reason"] for r in rows] == ["Pull toward the gap.", "Wait for the load."]
        assert summary["marks_with_reason"] == 2

    def test_an_order_match_needs_the_same_action(self, tmp_path: Path) -> None:
        """A call whose action differs from the mark is never paired with it."""
        run = make_drifted_run(tmp_path / "run")
        calls = [json.loads(line) for line in (run / "brain-calls.jsonl").read_text().splitlines()]
        calls[0]["action"] = ["let_go", 0.0]
        (run / "brain-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
        rows, _ = join_run(run)
        assert rows[0]["reason"] == ""


def write_run(folder: Path, marks: list[tuple[str, int, str]], calls: list[tuple[str, int, str, str]]) -> Path:
    """Write a run with the given (agent, board turn, action) marks and (agent, call turn, action, reason) calls."""
    (folder / "data").mkdir(parents=True)
    db = sqlite3.connect(folder / "data" / "marcus.db")
    db.execute("create table persistence (collection text, key text, data text, stored_at text)")
    for n, (agent, turn, kind) in enumerate(marks):
        what = "act " + json.dumps({"agent": agent, "turn": turn, "kind": kind, "angle_deg": 0.0})
        db.execute("insert into persistence values ('decisions', ?, ?, '')",
                   (f"dec_{n}", json.dumps({"decision_id": f"dec_{n}", "timestamp": f"t{n:03d}", "what": what})))
    db.commit()
    db.close()
    word = {"hold": "HOLD", "let_go": "LET GO"}
    lines = [json.dumps({"turn": turn, "agent": agent, "action": [kind, 0.0],
                         "answer": f"{reason}\nACTION: {word[kind]}"}) for agent, turn, kind, reason in calls]
    (folder / "brain-calls.jsonl").write_text("".join(line + "\n" for line in lines))
    return folder


class TestAlignment:
    """Test suite for aligning the call log's rounds with the board's turns (Codex review of PR #5)."""

    def test_repeated_actions_keep_their_own_reasons_across_an_empty_turn(self, tmp_path: Path) -> None:
        """Board turns 2 and 3 pair with call rounds 1 and 2, never swapped, though both are HOLD."""
        run = write_run(tmp_path / "run", marks=[("ant-001", 2, "hold"), ("ant-001", 3, "hold")],
                        calls=[("ant-001", 1, "hold", "First reason."), ("ant-001", 2, "hold", "Second reason.")])
        rows, _ = join_run(run)
        assert [(r["turn"], r["reason"]) for r in rows] == [(2, "First reason."), (3, "Second reason.")]

    def test_a_mismatched_round_does_not_block_the_next(self, tmp_path: Path) -> None:
        """A round whose action differs from its turn's mark stays unmatched, and the next round still matches."""
        run = write_run(tmp_path / "run", marks=[("ant-001", 5, "hold"), ("ant-001", 9, "hold")],
                        calls=[("ant-001", 4, "let_go", "Let go."), ("ant-001", 7, "hold", "Hold on.")])
        rows, summary = join_run(run)
        assert [r["reason"] for r in rows] == ["", "Hold on."] and summary["turns_disagreeing"] == 1
