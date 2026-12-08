"""
Unit tests for the vision dial: what every ant is shown besides its own grip.
"""

import hashlib

import pytest

from piano_movers.ant_brain import SYSTEM, system_prompt, turn_prompt
from piano_movers.ants import SMALL
from piano_movers.geometry import ANT_SIM_SMALL, ANT_SIM_SMALL_LOAD
from piano_movers.world import Action, World

pytestmark = pytest.mark.unit

GRIP_SHA = "9a75504795521a7e22f4a7e9e21af025b32f155f060cc6ee9195428cb3416016"


@pytest.fixture
def world() -> World:
    """A small load in the puzzle with two ants on it, one pulling."""
    b = ANT_SIM_SMALL
    w = World(ANT_SIM_SMALL_LOAD, SMALL, seed=1, board=b, start=(b.slit1 / 2, b.breadth / 2, 0.0))
    w.attach(0, "ant-a")
    w.attach(7, "ant-b")
    w.act(7, Action("pull", 10.0))
    return w


class TestView:
    """Test suite for World.view."""

    def test_grip_setting_shows_nothing_more(self, world: World) -> None:
        """At the grip setting there is no shared view."""
        assert world.view("grip") is None

    def test_load_setting_shows_the_load_and_every_ant(self, world: World) -> None:
        """At the load setting the view holds the load's pose and one entry per holding ant."""
        view = world.view("load")
        assert view is not None and "load" in view and len(view["ants"]) == 2 and "arena" not in view

    def test_board_setting_adds_the_walls(self, world: World) -> None:
        """At the board setting the view also holds the arena with its two walls and openings."""
        view = world.view("board")
        assert view is not None and len(view["arena"]["walls"]) == 2

    def test_view_never_names_the_puzzle_states(self, world: World) -> None:
        """The view describes geometry only; it never names the paper's states or the dead end."""
        text = str(world.view("board")).lower()
        assert "dead end" not in text and "state" not in text


class TestPrompts:
    """Test suite for the instructions at each setting."""

    def test_grip_instructions_are_unchanged(self) -> None:
        """At the grip setting the instructions are byte-identical to those already used."""
        assert hashlib.sha256(system_prompt("grip").encode()).hexdigest() == GRIP_SHA == \
            hashlib.sha256(SYSTEM.encode()).hexdigest()

    def test_board_instructions_say_it_can_see_the_walls(self) -> None:
        """At the board setting the ant is told it can see the walls and openings."""
        assert "you can see" in system_prompt("board").lower() and "walls" in system_prompt("board")

    def test_turn_prompt_shows_the_view(self, world: World) -> None:
        """At the load setting, the turn prompt includes where the load is and what the other ants do."""
        sense = world.sense(0, vision="load")
        assert "The load's centre" in turn_prompt(sense) and "ant at" in turn_prompt(sense)

    def test_grip_turn_prompt_is_unchanged(self, world: World) -> None:
        """At the grip setting the turn prompt has no view in it."""
        assert "The load's centre" not in turn_prompt(world.sense(0))


class TestYou:
    """Test suite for an ant finding itself in the shared view."""

    def test_own_entry_is_marked(self, world: World) -> None:
        """In the list of holding ants, the ant's own entry is marked as itself."""
        prompt = turn_prompt(world.sense(7, vision="load"))
        assert sum("(you)" in line for line in prompt.splitlines()) == 1
