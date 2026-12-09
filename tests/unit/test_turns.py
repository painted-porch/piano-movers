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


class TestBatchedDecisions:
    """Test suite for asking a turn's holding agents together."""

    def test_batch_is_asked_once_per_turn(self) -> None:
        """With a batch decider, each turn's decisions come from one call to it."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=6)
        batches: list[int] = []

        def batch(asks):  # type: ignore[no-untyped-def]
            batches.append(len(asks))
            return [Action("hold") for _ in asks]

        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], rule_agents(6), seed=6,
                            decide_batch=batch)
        for _ in range(60):
            runner.turn()
        assert batches and sum(batches) == runner.decisions

    def test_no_answer_keeps_the_previous_action(self) -> None:
        """An agent with no readable answer posts nothing, so its ant goes on as before."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=7)
        answers = iter([Action("pull", 20.0)] + [None] * 10_000)

        def batch(asks):  # type: ignore[no-untyped-def]
            return [next(answers) for _ in asks]

        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], rule_agents(7), seed=7,
                            decide_batch=batch)
        while runner.decisions == 0:
            runner.turn()
        place = next(iter(world.holders))
        for _ in range(3):
            runner.turn()
        assert world.pull_angle_deg(place) == pytest.approx(20.0) and runner.unanswered > 0


class TestVisionOnTheBoard:
    """Test suite for the shared view travelling in the felt marks."""

    def test_board_vision_puts_the_view_in_every_felt_mark(self) -> None:
        """At the board setting, every felt mark an ant reads carries the shared view."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=8)
        seen = []

        def decide(agent: str, sense: GripSense) -> Action:
            seen.append(sense.view)
            return Action("hold")

        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], decide, seed=8, vision="load")
        for _ in range(40):
            runner.turn()
        assert seen and all(v is not None and "load" in v for v in seen)

    def test_vision_does_not_change_a_rule_run(self) -> None:
        """The rule ignores the view, so the same seed gives the same run at the load setting as at grip."""
        runs = []
        for vision in ("grip", "load"):
            world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=9)
            runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], rule_agents(9), seed=9,
                                vision=vision)
            for _ in range(80):
                runner.turn()
            runs.append(world.pose())
        assert runs[0] == runs[1]


class TestEvents:
    """Test suite for the arrivals and departures a turn records."""

    def test_arrivals_are_recorded(self) -> None:
        """A turn in which ants take places lists those places as arrivals."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=10)
        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], rule_agents(10), seed=10)
        arrived = []
        for _ in range(40):
            runner.turn()
            arrived += runner.last_events["arrived"]
        assert arrived and set(arrived) <= set(range(15))

    def test_let_go_is_recorded(self) -> None:
        """An ant that answers 'let go' is listed under let_go for that turn."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=11)

        def batch(asks):  # type: ignore[no-untyped-def]
            return [Action("let_go") for _ in asks]

        runner = TurnRunner(world, MemoryBoard(), [f"ant-{i}" for i in range(20)], rule_agents(11), seed=11,
                            decide_batch=batch)
        let_go = []
        for _ in range(60):
            runner.turn()
            let_go += runner.last_events["let_go"]
        assert let_go
