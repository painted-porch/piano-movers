"""
Unit tests for the mixed colony: a few rule agents among model agents.
"""

import pytest

from piano_movers.mixed import colony_agents, mixed_batch, no_pull
from piano_movers.world import Action, GripSense

pytestmark = pytest.mark.unit


def sense() -> GripSense:
    """Return a plain grip sense."""
    return GripSense("one side of the long bar", 0.0, 0.0, 0.0, False, None, 0.0, None)


class TestMixedBatch:
    """Test suite for mixed_batch."""

    def test_rule_agents_decide_by_rule_and_others_by_model_in_order(self) -> None:
        """Answers come back in the order asked, each from the right decider."""
        asked: list[list[str]] = []

        def model(asks: list[tuple[str, GripSense]]) -> list[Action | None]:
            asked.append([agent for agent, _ in asks])
            return [Action("pull", 10.0) for _ in asks]

        decide = mixed_batch(model, {"rule-000"}, lambda agent, s: Action("let_go"))
        got = decide([("ant-001", sense()), ("rule-000", sense()), ("ant-002", sense())])
        assert ([a.kind if a else None for a in got], asked) == (["pull", "let_go", "pull"], [["ant-001", "ant-002"]])

    def test_model_is_not_called_when_only_rule_agents_hold(self) -> None:
        """A turn with only rule agents holding makes no model call."""
        calls: list[int] = []

        def model(asks: list[tuple[str, GripSense]]) -> list[Action | None]:
            calls.append(len(asks))
            return []

        mixed_batch(model, {"rule-000"}, lambda agent, s: Action("hold"))([("rule-000", sense())])
        assert calls == []


class TestNoPull:
    """Test suite for no_pull, the check arm's rule."""

    def test_pull_becomes_hold(self) -> None:
        """A pull is replaced by holding on."""
        assert no_pull(lambda agent, s: Action("pull", 20.0))("rule-000", sense()).kind == "hold"

    def test_let_go_is_kept(self) -> None:
        """Letting go is left as it is, so these agents come and go like rule agents."""
        assert no_pull(lambda agent, s: Action("let_go"))("rule-000", sense()).kind == "let_go"


class TestColonyAgents:
    """Test suite for colony_agents."""

    def test_rule_agents_are_spread_out(self) -> None:
        """Three rule agents in thirty sit at 0, 10 and 20."""
        assert [i for i, a in enumerate(colony_agents(30, 3)) if a.startswith("rule")] == [0, 10, 20]

    def test_first_agent_to_grab_is_a_model_agent(self) -> None:
        """Agent 1, who takes the first grip of a run, asks the model as in a colony with no rule agents."""
        assert colony_agents(30, 3)[1] == "ant-001"
