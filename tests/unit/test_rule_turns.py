"""
Unit tests for the model ant's rules played in turns through the world.
"""

import numpy as np
import pytest

from piano_movers.ants import SMALL, equilibrium_carriers
from piano_movers.geometry import ANT_SIM_SMALL_LOAD
from piano_movers.rule_turns import RuleTurns
from piano_movers.world import World

pytestmark = pytest.mark.unit


class TestRuleTurns:
    """Test suite for RuleTurns."""

    def test_first_turn_can_only_attach(self) -> None:
        """On an empty load, a turn can only bring ants on."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=1)
        driver = RuleTurns(world, seed=1, turn_seconds=1.0)
        driver.turn()
        assert all(world.holder(s) is not None for s in range(15) if s not in world.empty_sites())

    def test_ants_arrive_and_leave_toward_eq12(self) -> None:
        """Over a long open-space run the number holding the small load averages near Eq. 12's 8.1."""
        world = World(ANT_SIM_SMALL_LOAD, SMALL, seed=2)
        driver = RuleTurns(world, seed=2, turn_seconds=1.0)
        counts = []
        for k in range(600):
            driver.turn()
            if k >= 200:
                counts.append(len(world.holders))
        assert np.mean(counts) == pytest.approx(equilibrium_carriers(SMALL), rel=0.25)
