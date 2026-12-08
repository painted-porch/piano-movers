"""
Unit tests for the world that outside decision-makers (rules or AI agents) drive.
"""

import numpy as np
import pytest

from piano_movers.ants import LARGE, SMALL
from piano_movers.geometry import ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD, ANT_SIM_SMALL_LOAD
from piano_movers.world import Action, World, describe_site

pytestmark = pytest.mark.unit


@pytest.fixture
def world() -> World:
    """A small load in open space, nobody holding it yet."""
    return World(ANT_SIM_SMALL_LOAD, SMALL, seed=1)


class TestJoining:
    """Test suite for ants taking and leaving places on the load."""

    def test_every_place_starts_empty(self, world: World) -> None:
        """At the start all 15 places on the small load are free."""
        assert len(world.empty_sites()) == 15

    def test_attach_takes_a_place(self, world: World) -> None:
        """An ant that attaches holds its place, and the place is no longer free."""
        world.attach(3, "ant-1")
        assert 3 not in world.empty_sites() and world.holder(3) == "ant-1"

    def test_let_go_frees_the_place(self, world: World) -> None:
        """Letting go empties the place."""
        world.attach(3, "ant-1")
        world.act(3, Action("let_go"))
        assert 3 in world.empty_sites()


class TestSensing:
    """Test suite for what an ant senses at its grip."""

    def test_new_ant_knows_the_way(self, world: World) -> None:
        """Right after attaching, an ant is told which way the exit is."""
        world.attach(0, "ant-1")
        assert world.sense(0).exit_angle_deg is not None

    def test_the_way_is_forgotten_after_informed_time(self, world: World) -> None:
        """After the informed time has passed, the ant no longer knows the way."""
        world.attach(0, "ant-1")
        world.advance(world.informed_seconds + 0.5)
        assert world.sense(0).exit_angle_deg is None

    def test_still_load_feels_no_motion(self, world: World) -> None:
        """Nobody pulling: the grip feels no motion."""
        world.attach(5, "ant-1")
        world.act(5, Action("hold"))
        assert world.sense(5).felt_speed_mm_s == pytest.approx(0.0, abs=1e-6)

    def test_site_is_described_in_words(self) -> None:
        """Every place on the load has a plain description of where it is."""
        assert all(describe_site(ANT_SIM_SMALL_LOAD, 15, i) for i in range(15))


class TestActing:
    """Test suite for pulling and the load's response."""

    def test_pulling_moves_the_load(self, world: World) -> None:
        """Ants pulling straight out from the front move the load."""
        for site in world.empty_sites()[:6]:
            world.attach(site, f"ant-{site}")
            world.act(site, Action("pull", 0.0))
        before = np.array(world.pose()[:2])
        world.advance(2.0)
        assert np.linalg.norm(np.array(world.pose()[:2]) - before) > 0.01

    def test_pull_angle_is_limited(self, world: World) -> None:
        """A pull asked for at 80 degrees is limited to 52."""
        world.attach(2, "ant-1")
        world.act(2, Action("pull", 80.0))
        assert world.pull_angle_deg(2) == pytest.approx(52.0)

    def test_ant_near_a_wall_is_knocked_off(self) -> None:
        """Ants that pull the load against the arena's edge end up pressed to it and are knocked off."""
        b, load = ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD
        world = World(load, LARGE, seed=1, board=b, start=(b.slit1 / 2, load.long_bar / 2 + 0.3, 0.0))
        downward = [i for i in world.empty_sites() if world.colony.site_normal[i][1] < -0.5]
        for site in downward:
            world.attach(site, f"ant-{site}")
            world.act(site, Action("pull", 0.0))
        knocked = world.advance(20.0)
        assert knocked
