"""
Unit tests for the stuck-moment probe's picking and scoring.
"""

import json
from pathlib import Path

import pytest

from piano_movers.geometry import ANT_SIM_SMALL
from piano_movers.probe import load_moments, pick, pull_world_deg, tally, toward_opening

pytestmark = pytest.mark.unit


def write_run(root: Path, states: dict[int, str], calls: list[dict[str, object]]) -> Path:
    """Write a run folder with a turn record and a model-call record."""
    run = root / "haiku-load-seed1"
    run.mkdir()
    (run / "turns.jsonl").write_text("".join(json.dumps({"turn": t, "state": s}) + "\n" for t, s in states.items()))
    (run / "brain-calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    return run


def call(turn: int, agent: str = "ant-001", action: list[object] | None = None, ok: bool = True) -> dict[str, object]:
    """Return one recorded model call."""
    return {"turn": turn, "agent": agent, "prompt": "p", "sense": {}, "ok": ok,
            "action": action if action is not None else ["hold", 0.0]}


def sense_at(x: float, y: float, facing: float) -> dict[str, object]:
    """Return a sense with the load's centre and the ant's facing."""
    return {"facing_world_deg": facing, "view": {"load": {"centre_cm": [x, y]}}}


class TestLoadMoments:
    """Test suite for load_moments."""

    def test_keeps_only_answered_calls_in_the_wanted_state(self, tmp_path: Path) -> None:
        """Calls made while the load was elsewhere, or that failed, are left out."""
        run = write_run(tmp_path, {1: "a", 2: "b", 3: "b"}, [call(1), call(2), call(3, ok=False)])
        assert [m["turn"] for m in load_moments(run, {"b"})] == [2]


class TestPick:
    """Test suite for pick."""

    def test_picks_at_most_one_moment_per_turn_and_repeats_with_the_seed(self, tmp_path: Path) -> None:
        """Two agents on one turn give one moment; the same seed picks the same moments."""
        moments = [{"run": "r", "turn": t, "agent": a} for t in range(10) for a in ("x", "y")]
        first, again = pick(moments, 4, seed=8), pick(moments, 4, seed=8)
        assert (len({m["turn"] for m in first}), first) == (4, again)


class TestScoring:
    """Test suite for pull_world_deg, toward_opening and tally."""

    def test_pull_angle_is_clipped_to_the_reach(self) -> None:
        """A pull asked beyond 52 degrees is taken at 52, as the world takes it."""
        assert pull_world_deg({"facing_world_deg": 90.0}, 80.0) == 142.0

    def test_pull_straight_at_the_opening_counts_as_toward_it(self) -> None:
        """An ant facing the opening and pulling straight out pulls toward it."""
        b = ANT_SIM_SMALL
        assert toward_opening(sense_at(0.0, b.breadth / 2, 0.0), ["pull", 0.0], b) is True

    def test_pull_away_from_the_opening_does_not_count(self) -> None:
        """An ant pulling the other way does not pull toward the opening."""
        b = ANT_SIM_SMALL
        assert toward_opening(sense_at(0.0, b.breadth / 2, 180.0), ["pull", 0.0], b) is False

    def test_tally_counts_each_kind(self) -> None:
        """Pulls, holds, let-gos and unreadable answers are each counted."""
        got = tally([["pull", 0.0], ["hold", 0.0], None, ["let_go", 0.0]], [True, None, None, None])
        assert got == {"asked": 4, "pull": 1, "hold": 1, "let_go": 1, "no_answer": 1, "pull_toward_opening": 1}
