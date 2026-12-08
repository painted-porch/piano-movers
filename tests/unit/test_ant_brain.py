"""
Unit tests for the AI ant: what it is told, and how its answers are read.
"""

import pytest

from piano_movers.ant_brain import SYSTEM, parse_action, turn_prompt
from piano_movers.world import Action, GripSense

pytestmark = pytest.mark.unit

INFORMED = GripSense(where="the outer face of the short crossbar, at the front of the load", felt_angle_deg=15.0,
                     felt_speed_mm_s=2.0, felt_force_f0=4.5, near_wall=False, exit_angle_deg=-30.0,
                     holding_seconds=3.0, pulling_angle_deg=None)
FORGOT = GripSense(where="one side of the long bar", felt_angle_deg=-40.0, felt_speed_mm_s=0.0,
                   felt_force_f0=0.0, near_wall=False, exit_angle_deg=None, holding_seconds=30.0,
                   pulling_angle_deg=12.0)


class TestWhatItIsTold:
    """Test suite for the prompts."""

    def test_system_says_it_cannot_talk(self) -> None:
        """The ant is told it cannot see, hear or talk to the other ants."""
        assert "cannot see, hear or talk to" in SYSTEM

    def test_system_gives_the_pulling_limit(self) -> None:
        """The ant is told it can pull at most 52 degrees either side of straight out."""
        assert "52" in SYSTEM

    def test_informed_ant_is_told_the_way(self) -> None:
        """An ant that still knows the way is told which way the next opening is."""
        assert "-30" in turn_prompt(INFORMED)

    def test_forgetful_ant_is_not_told_the_way(self) -> None:
        """After its first seconds the ant is told it no longer remembers the way, and given no direction."""
        prompt = turn_prompt(FORGOT)
        assert "no longer remember" in prompt and "next opening is toward" not in prompt

    def test_still_load_is_described_as_still(self) -> None:
        """When the load does not move at the grip, the ant is told it feels no motion."""
        assert "not moving" in turn_prompt(FORGOT)


class TestReadingAnswers:
    """Test suite for parse_action."""

    def test_pull_with_angle(self) -> None:
        """'ACTION: PULL -20' is a pull at -20 degrees."""
        assert parse_action("I will pull.\nACTION: PULL -20") == Action("pull", -20.0)

    def test_hold(self) -> None:
        """'ACTION: HOLD' is a hold."""
        assert parse_action("ACTION: HOLD") == Action("hold")

    def test_let_go(self) -> None:
        """'ACTION: LET GO' lets go."""
        assert parse_action("Tired.\nACTION: LET GO") == Action("let_go")

    def test_last_action_line_wins(self) -> None:
        """If the answer names two actions, the last ACTION line counts."""
        assert parse_action("ACTION: HOLD\nOn second thought.\nACTION: PULL 10") == Action("pull", 10.0)

    def test_no_action_line_is_unreadable(self) -> None:
        """An answer with no ACTION line cannot be read."""
        assert parse_action("I think I should pull a bit.") is None


class TestBrevity:
    """Test suite for the shortened instructions."""

    def test_system_asks_for_brief_reasoning(self) -> None:
        """The ant is asked to think in at most two short sentences before its action line."""
        assert "at most two short sentences" in SYSTEM
