"""
Unit tests for the model ant's rules played in turns through the world.
"""

import math

import numpy as np
import pytest

from piano_movers.ants import SMALL, equilibrium_carriers
from piano_movers.geometry import ANT_SIM_SMALL_LOAD
from piano_movers.rule_turns import RuleTurns, dice_decide
from piano_movers.world import Action, GripSense, World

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


def _sense(exit_angle: float | None = None, force: float = 0.0) -> GripSense:
    """Return a grip sense with the load tugging straight out at ``force``."""
    return GripSense(where="front", felt_angle_deg=0.0, felt_speed_mm_s=1.0 if force else 0.0,
                     felt_force_f0=force, near_wall=False, exit_angle_deg=exit_angle,
                     holding_seconds=5.0, pulling_angle_deg=None)


class TestDiceDecide:
    """Test suite for dice_decide, the pure-chance baseline ant."""

    @staticmethod
    def _draws(sense: GripSense, n: int = 4000) -> list[Action]:
        rng = np.random.default_rng(3)
        return [dice_decide(sense, SMALL, rng, 1.0) for _ in range(n)]

    def test_lets_go_at_the_model_rate(self) -> None:
        """It lets go at the model's k_off rate, so the load carries as many ants as with the rule."""
        draws = self._draws(_sense())
        share = sum(a.kind == "let_go" for a in draws) / len(draws)
        assert share == pytest.approx(1 - math.exp(-SMALL.k_off), abs=0.01)

    def test_pulls_half_the_time_whatever_it_feels(self) -> None:
        """Pulling is a coin toss (Eq. 14 at zero force), even when the load tugs hard."""
        draws = [a for a in self._draws(_sense(force=5.0)) if a.kind != "let_go"]
        assert sum(a.kind == "pull" for a in draws) / len(draws) == pytest.approx(0.5, abs=0.03)

    def test_ignores_the_way_out(self) -> None:
        """A newly arrived ant told the way does not pull toward it."""
        pulls = [a.angle_deg for a in self._draws(_sense(exit_angle=30.0)) if a.kind == "pull"]
        assert sum(abs(x - 30.0) < 1 for x in pulls) / len(pulls) < 0.05

    def test_pull_direction_is_uniform_within_reach(self) -> None:
        """Pull directions spread evenly over the ant's reach of plus or minus 52 degrees."""
        pulls = np.array([a.angle_deg for a in self._draws(_sense()) if a.kind == "pull"])
        assert (abs(pulls.max()) <= 52, abs(pulls.min()) <= 52, abs(float(pulls.mean())) < 3,
                float(pulls.std()) == pytest.approx(104 / math.sqrt(12), rel=0.05)) == (True, True, True, True)
