"""
Unit tests for the shared board (in memory) and its marks.
"""

import pytest

from piano_movers.board import (
    Felt,
    Grip,
    MemoryBoard,
    Posted,
    decode_felt,
    decode_posted,
    encode_felt,
    encode_posted,
)
from piano_movers.world import Action, GripSense

pytestmark = pytest.mark.unit

SENSE = GripSense(where="the outer face of the short crossbar, at the front of the load", felt_angle_deg=12.0,
                  felt_speed_mm_s=1.5, felt_force_f0=3.2, near_wall=False, exit_angle_deg=-20.0,
                  holding_seconds=4.0, pulling_angle_deg=10.0)


class TestMarks:
    """Test suite for encoding marks as text."""

    def test_felt_mark_survives_the_board(self) -> None:
        """A felt mark read back equals the one posted."""
        felt = Felt(7, SENSE, knocked_off=False)
        assert decode_felt(encode_felt(felt)) == felt

    def test_action_mark_survives_the_board(self) -> None:
        """An action mark read back equals the one posted."""
        posted = Posted("ant-3", 7, Action("pull", -30.0))
        assert decode_posted(encode_posted(posted)) == posted


class TestMemoryBoard:
    """Test suite for MemoryBoard."""

    def test_no_card_until_one_is_opened(self) -> None:
        """An ant asking before any place is free gets nothing."""
        assert MemoryBoard().pull_grip("ant-1") is None

    def test_an_opened_place_is_given_once(self) -> None:
        """A free place's card goes to one ant only."""
        board = MemoryBoard()
        board.open_grip(4)
        first, second = board.pull_grip("ant-1"), board.pull_grip("ant-2")
        assert (first is not None and first.place == 4, second) == (True, None)

    def test_world_reads_the_newest_action(self) -> None:
        """The world reads the newest action posted on a place."""
        board = MemoryBoard()
        grip = Grip("grip-1", 2)
        board.post_action("ant-1", grip, Posted("ant-1", 1, Action("hold")))
        board.post_action("ant-1", grip, Posted("ant-1", 2, Action("pull", 5.0)))
        assert board.read_actions([2])[2].action == Action("pull", 5.0)

    def test_closing_a_card_leaves_its_last_action_readable(self) -> None:
        """An ant that lets go and closes its card leaves its 'let go' on the board for the world to read."""
        board = MemoryBoard()
        grip = Grip("grip-1", 6)
        board.post_action("ant-1", grip, Posted("ant-1", 3, Action("let_go")))
        board.close_grip("ant-1", grip)
        assert board.read_actions([6])[6].action == Action("let_go")


class TestNotBareJson:
    """Test suite for marks the kernel will accept as plain strings."""

    def test_marks_do_not_start_as_json(self) -> None:
        """A stored mark does not begin with a brace, so the kernel keeps it as text."""
        felt = encode_felt(Felt(1, SENSE))
        act = encode_posted(Posted("ant-1", 1, Action("hold")))
        assert not felt.startswith("{") and not act.startswith("{")
