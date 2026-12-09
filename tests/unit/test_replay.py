"""
Unit tests for turning a run's record into replay data.
"""

import json
from pathlib import Path

import pytest

from piano_movers.ants import EMPTY, LIFTER, PULLER
from piano_movers.geometry import ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD
from piano_movers.replay import KINDS, replay_data

pytestmark = pytest.mark.unit

PLACES = 15


def write_run(root: Path, rows: list[dict[str, object]]) -> Path:
    """Write a run folder holding only a turn record."""
    run = root / "run"
    run.mkdir()
    (run / "turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run


def row(t: int, roles: list[int], rule: list[int] | None = None, state: str | None = "a") -> dict[str, object]:
    """Return one turn's record."""
    return {"turn": t, "t": float(t), "x": 1.0, "y": 0.9, "theta": 0.1, "state": state, "roles": roles,
            "phi": [0.2] * PLACES, "rule_places": rule or []}


class TestReplayData:
    """Test suite for replay_data."""

    def test_one_frame_per_turn(self, tmp_path: Path) -> None:
        """Every turn becomes one frame."""
        run = write_run(tmp_path, [row(t, [EMPTY] * PLACES) for t in range(1, 6)])
        assert len(replay_data(ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, run)["frames"]) == 5

    def test_kinds_name_holder_newcomer_and_rule_agent(self, tmp_path: Path) -> None:
        """A holder, a puller that just arrived, and a rule agent's place each get their own kind."""
        roles = [LIFTER, PULLER, PULLER] + [EMPTY] * (PLACES - 3)
        run = write_run(tmp_path, [row(1, roles, rule=[2])])
        ants = replay_data(ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, run)["frames"][0][4]
        assert [KINDS[kind] for _, kind, _ in ants] == ["holding", "informed", "rule"]

    def test_a_pulling_ant_keeps_its_pull_and_a_holder_has_none(self, tmp_path: Path) -> None:
        """Pullers carry their pull angle; holders are drawn straight out."""
        run = write_run(tmp_path, [row(1, [LIFTER, PULLER] + [EMPTY] * (PLACES - 2))])
        ants = replay_data(ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, run)["frames"][0][4]
        assert [pull for _, _, pull in ants] == [0.0, 0.2]

    def test_unclassified_state_is_minus_one(self, tmp_path: Path) -> None:
        """A turn the state classifier could not place is marked -1."""
        run = write_run(tmp_path, [row(1, [EMPTY] * PLACES, state=None)])
        assert replay_data(ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, run)["frames"][0][3] == -1
