"""
Unit tests for keeping each ant's reason on the board with its action.

Until this change an action mark held who acted, on which turn and the
action, and the ant's reason lived only in the runner's ``brain-calls.jsonl``.
Now the reason the model gave travels with the action: inside the mark's own
text always, and as the marker's ``why`` when the kernel takes ``why`` on
``report_task_progress`` (kernel issue #1109, contract 2.3.0).

No ant reads action marks (only the world does, to move the load), so the
reason changes the record, not what any ant is shown.
"""

from typing import Any

import pytest

from piano_movers.ant_brain import action_with_reason, answer_reason
from piano_movers.board import Grip, MarcusBoard, Posted, decode_posted, encode_posted
from piano_movers.world import Action

pytestmark = pytest.mark.unit

ANSWER = ("I'm the only ant holding, and the opening lies toward +11 degrees, which is within my pulling range. "
          "I'll pull that way.\nACTION: PULL 11")


class FakeClient:
    """Records every tool call and answers success."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Record the call and accept it."""
        self.calls.append((name, arguments))
        return {"success": True}


class TestAnswerReason:
    """Test suite for reading the reason out of a model's answer."""

    def test_the_reason_is_the_answer_without_its_action_line(self) -> None:
        """Everything before the ACTION line is the reason."""
        assert answer_reason(ANSWER) == ("I'm the only ant holding, and the opening lies toward +11 degrees, which "
                                         "is within my pulling range. I'll pull that way.")

    def test_an_answer_with_no_reasoning_has_an_empty_reason(self) -> None:
        """A bare action line gives no reason."""
        assert answer_reason("ACTION: HOLD") == ""

    def test_the_action_carries_the_reason(self) -> None:
        """The parsed action keeps the answer's reason and its choice."""
        action = action_with_reason(ANSWER)
        assert action is not None and (action.kind, action.angle_deg, action.why) == (
            "pull", 11.0, answer_reason(ANSWER))

    def test_the_reason_does_not_change_what_the_world_does(self) -> None:
        """Two actions differing only in reason are the same action to the world."""
        assert Action("pull", 11.0, why="one reason") == Action("pull", 11.0, why="another")


class TestReasonInTheMark:
    """Test suite for the reason inside the action mark's text."""

    def test_the_reason_survives_the_board(self) -> None:
        """A mark read back keeps its reason."""
        posted = Posted("ant-3", 7, Action("pull", -30.0, why="the wall is ahead"))
        assert decode_posted(encode_posted(posted)).action.why == "the wall is ahead"

    def test_an_old_mark_without_a_reason_still_reads(self) -> None:
        """Marks from earlier runs, with no why, decode with an empty reason."""
        old = 'act {"agent": "ant-024", "turn": 94, "kind": "hold", "angle_deg": 0.0}'
        assert decode_posted(old).action.why == ""

    def test_a_mark_with_no_reason_is_written_as_before(self) -> None:
        """A reasonless action (a rule ant) is encoded exactly as earlier runs wrote it."""
        assert "why" not in encode_posted(Posted("ant-1", 2, Action("hold")))


class TestReasonOnTheKernel:
    """Test suite for sending the reason with the progress report."""

    def _post(self, progress_why: bool) -> dict[str, Any]:
        client = FakeClient()
        board = MarcusBoard(client, "project-1", progress_why=progress_why)
        board.post_action("ant-3", Grip("card-1", 4), Posted("ant-3", 9, Action("hold", why="the load is stuck")))
        return client.calls[-1][1]

    def test_the_reason_goes_in_the_mark_text_on_any_kernel(self) -> None:
        """The observation always carries the reason."""
        assert "the load is stuck" in self._post(progress_why=False)["observation"]

    def test_the_why_argument_is_sent_only_to_a_kernel_that_takes_it(self) -> None:
        """Without progress_why the report carries no why argument, as the pinned kernel requires."""
        assert "why" not in self._post(progress_why=False)

    def test_the_reason_is_the_markers_why_on_a_kernel_that_takes_it(self) -> None:
        """With progress_why the reason is also the marker's why."""
        assert self._post(progress_why=True)["why"] == "the load is stuck"
