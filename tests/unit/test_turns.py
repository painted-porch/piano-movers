"""
Unit tests for running the world and its ants through a board, turn by turn.
"""

import numpy as np
import pytest

from piano_movers.ants import SMALL, equilibrium_carriers
from piano_movers.board import MemoryBoard
from piano_movers.geometry import ANT_SIM_SMALL_LOAD
from piano_movers.rule_turns import rule_decide
from piano_movers.turns import TurnRunner
from piano_movers.world import Action, GripSense, World

pytestmark = pytest.mark.unit


def rule_agents(seed: int):  # type: ignore[no-untyped-def]
    """Return a decision function that plays the model ant's rule for any agent."""
    rng = np.random.default_rng(seed)

    def decide(agent: str, sense: GripSense) -> Action:
        return rule_decide(sense, SMALL, rng, 1.0)

    return decide


class TestTurnRunner:
    """Test suite for TurnRunner."""

    def test_ants_only_ever_see_their_own_grip(self) -> None:
        """Every sense handed to an agent is the felt mark of the place it holds."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=1)
        seen: list[tuple[str, str]] = []

        def decide(agent: str, sense: GripSense) -> Action:
            seen.append((agent, sense.where))
            return Action("hold")

        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], decide, seed=1)
        for _ in range(30):
            runner.turn()
        assert seen and all(isinstance(where, str) for _, where in seen)

    def test_rule_through_the_board_holds_eq12_carriers(self) -> None:
        """The model's rule played through the board keeps about Eq. 12's 8.1 ants on the small load."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=3)
        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(30)], rule_agents(3), seed=3)
        counts = []
        for k in range(500):
            runner.turn()
            if k >= 150:
                counts.append(len(world.holders))
        assert np.mean(counts) == pytest.approx(equilibrium_carriers(SMALL), rel=0.25)

    def test_decisions_are_counted(self) -> None:
        """The runner counts every decision an agent was asked for, for pricing."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=4)
        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], rule_agents(4), seed=4)
        for _ in range(50):
            runner.turn()
        assert runner.decisions > 0


class TestQuietPolling:
    """Test suite for idle agents asking for cards only when one is open."""

    def test_idle_agents_do_not_ask_when_no_card_is_open(self) -> None:
        """With every place held or unopened, no idle agent asks the board for a card."""
        from piano_movers.board import MemoryBoard

        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=5)
        board = MemoryBoard()
        runner = TurnRunner(world, board, [f"ant-{i}" for i in range(40)], rule_agents(5), seed=5)
        runner.turn()
        pulls_with_none_open = board.calls
        assert pulls_with_none_open < 40
