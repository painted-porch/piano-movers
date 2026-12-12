"""
Unit tests for the robustness probe's renderings (piano_movers.robust_probe).
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from piano_movers.ant_brain import parse_action, system_prompt, turn_prompt
from piano_movers.ants import SMALL
from piano_movers.geometry import ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD
from piano_movers.robust_probe import VISIONS, WORDINGS, TurnLogs, arena_view, instructions, message
from piano_movers.world import Action, World

pytestmark = pytest.mark.unit

BOARD, LOAD = ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD


def make_world(pull: float) -> World:
    """Return a small skirted load with two ants on it, one pulling at ``pull`` degrees."""
    w = World(LOAD, SMALL, seed=1, board=BOARD, start=(BOARD.slit1 / 2, BOARD.breadth / 2, 0.0))
    w.attach(0, "ant-a")
    w.attach(7, "ant-b")
    w.act(7, Action("pull", pull))
    w.advance(1.0)
    return w


@pytest.fixture
def board_sense() -> dict[str, Any]:
    """A recorded-style board-vision sense of the ant at place 0."""
    return asdict(make_world(10.0).sense(0, "board"))


@pytest.fixture
def other_sense() -> dict[str, Any]:
    """A board-vision sense from a different moment (the other ant pulls the other way)."""
    return asdict(make_world(-40.0).sense(0, "board"))


class TestInstructions:
    """Test suite for instructions."""

    @pytest.mark.parametrize("vision", ["grip", "load", "board"])
    def test_original_wording_is_the_colonies_instructions(self, vision: str) -> None:
        """The original wording reproduces the step 7 instructions exactly."""
        assert instructions(vision, "original") == system_prompt(vision)

    @pytest.mark.parametrize("wording", WORDINGS)
    def test_every_wording_ends_with_the_same_answer_forms(self, wording: str) -> None:
        """Every wording asks for the same three readable answer lines."""
        assert instructions("grip", wording).endswith("ACTION: PULL <degrees>\nACTION: HOLD\nACTION: LET GO")

    @pytest.mark.parametrize("vision", ["grip", "pose", "load", "board"])
    def test_goal_free_wording_never_mentions_the_nest(self, vision: str) -> None:
        """The goal-free instructions say nothing of the nest or of getting through."""
        text = instructions(vision, "goal-free").lower()
        assert ("nest" not in text, "get through" not in text) == (True, True)

    @pytest.mark.parametrize("wording", ["reworded-a", "reworded-b"])
    def test_rewordings_differ_from_the_original(self, wording: str) -> None:
        """A rewording shares no paragraph with the original."""
        original = set(instructions("board", "original").split("\n\n")[:-1])
        assert not original & set(instructions("board", wording).split("\n\n")[:-1])

    def test_unknown_vision_is_refused(self) -> None:
        """A vision outside VISIONS is a programming error."""
        with pytest.raises(ValueError):
            instructions("map", "original")

    def test_rewordings_have_no_pose_vision(self) -> None:
        """The pose vision is only defined for the original and goal-free wordings."""
        with pytest.raises(ValueError):
            instructions("pose", "reworded-a")


class TestMessage:
    """Test suite for message."""

    def test_board_rendering_of_a_board_moment_is_the_recorded_message(self, board_sense: dict[str, Any]) -> None:
        """Drawing a board moment at board vision gives back exactly what the ant was sent."""
        from piano_movers.world import GripSense

        assert message(board_sense, "board", "original", BOARD, LOAD) == turn_prompt(GripSense(**board_sense))

    def test_arena_view_matches_the_worlds_own(self, board_sense: dict[str, Any]) -> None:
        """The arena added to a load moment is the one the world shows at board vision."""
        view = board_sense["view"]
        assert arena_view(BOARD, LOAD) == {"arena": view["arena"], "load_shape": view["load_shape"]}

    def test_grip_rendering_drops_the_whole_view(self, board_sense: dict[str, Any]) -> None:
        """At grip vision nothing of the shared view is shown."""
        text = message(board_sense, "grip", "original", BOARD, LOAD)
        assert ("centre" in text, "Wall" in text, "Straight out" in text) == (False, False, False)

    def test_pose_rendering_shows_the_load_but_no_ant(self, board_sense: dict[str, Any]) -> None:
        """At pose vision the load's line is shown and no ant's."""
        text = message(board_sense, "pose", "original", BOARD, LOAD)
        assert ("load's centre" in text, "ant at" in text, "Wall" in text) == (True, False, False)

    def test_load_rendering_drops_the_arena(self, board_sense: dict[str, Any]) -> None:
        """At load vision the walls are not shown."""
        text = message(board_sense, "load", "original", BOARD, LOAD)
        assert ("ant at" in text, "Wall" in text) == (True, False)

    def test_goal_free_message_drops_the_nest_line(self, board_sense: dict[str, Any]) -> None:
        """The goal-free board message does not say where the nest is."""
        assert "nest" not in message(board_sense, "board", "goal-free", BOARD, LOAD)

    def test_scrambled_view_keeps_the_ants_own_grip(self, board_sense: dict[str, Any],
                                                    other_sense: dict[str, Any]) -> None:
        """A view from another moment replaces the shared lines but not the ant's own."""
        own = message(board_sense, "grip", "original", BOARD, LOAD).rsplit("\n", 1)[0]
        mixed = message(board_sense, "load", "original", BOARD, LOAD, view_from=other_sense)
        assert (mixed.startswith(own), mixed != message(board_sense, "load", "original", BOARD, LOAD)) == (True, True)

    @pytest.mark.parametrize("vision", VISIONS)
    def test_every_rendering_still_asks_the_question(self, board_sense: dict[str, Any], vision: str) -> None:
        """Every message ends with the turn's question."""
        assert message(board_sense, vision, "original", BOARD, LOAD).endswith("What do you do for the next second?")


def test_answer_forms_stay_readable() -> None:
    """The answer line every wording asks for is read by the colonies' parser."""
    assert parse_action("Short.\nACTION: PULL -12") == Action("pull", -12.0)


class TestBudget:
    """Test suite for Budget."""

    def test_a_call_whose_worst_case_would_pass_the_cap_is_refused(self) -> None:
        """Spent plus open reserves plus the new worst case may not pass the cap."""
        from piano_movers.robust_probe import Budget

        budget = Budget(1.0, spent_usd=0.5)
        assert (budget.reserve(0.4), budget.reserve(0.2)) == (True, False)

    def test_settling_charges_the_real_cost_and_frees_the_reserve(self) -> None:
        """After settling, only the real cost counts against the cap."""
        from piano_movers.robust_probe import Budget

        budget = Budget(1.0)
        budget.reserve(0.9)
        budget.settle(0.9, 0.1)
        assert (round(budget.spent_usd, 6), budget.held_usd, budget.reserve(0.85)) == (0.1, 0.0, True)


class TestTurnLogs:
    """Test suite for reading a colony run's turn log once and reusing it."""

    @staticmethod
    def write_run(root: Path, run: str, turns: int) -> Path:
        """Write a run folder whose ``turns.jsonl`` holds ``turns`` numbered turns."""
        (root / run).mkdir(parents=True)
        log = root / run / "turns.jsonl"
        log.write_text("\n".join(json.dumps({"turn": t, "x": float(t)}) for t in range(turns)))
        return log

    def test_a_turn_and_the_one_before_it_are_returned(self, tmp_path: Path) -> None:
        """The pair for turn 3 is turns 2 and 3."""
        self.write_run(tmp_path, "run-a", 5)

        before, after = TurnLogs(tmp_path).pair("run-a", 3)

        assert (before["turn"], after["turn"]) == (2, 3)

    def test_each_run_is_read_from_disk_once(self, tmp_path: Path) -> None:
        """A second request for the same run reuses the parsed log, even after the file is gone."""
        log = self.write_run(tmp_path, "run-a", 5)
        logs = TurnLogs(tmp_path)
        logs.pair("run-a", 1)
        log.unlink()

        assert logs.pair("run-a", 4)[1]["x"] == 4.0
