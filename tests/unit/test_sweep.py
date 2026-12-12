"""
Unit tests for the free robustness colonies (piano_movers.sweep).
"""

from collections import Counter

import numpy as np
import pytest

from piano_movers.sweep import Arm, counted, thinned
from piano_movers.world import Action, GripSense

pytestmark = pytest.mark.unit


def sense() -> GripSense:
    """Return a plain grip sense."""
    return GripSense("one side of the long bar", 0.0, 0.0, 0.0, False, None, 0.0, None)


class TestThinned:
    """Test suite for thinned."""

    def test_every_pull_becomes_a_hold_when_hold_extra_is_one(self) -> None:
        """With hold_extra 1 no pull survives."""
        decide = thinned(lambda a, s: Action("pull", 10.0), 1.0, np.random.default_rng(0))
        assert {decide("ant", sense()).kind for _ in range(20)} == {"hold"}

    def test_pulls_are_untouched_when_hold_extra_is_zero(self) -> None:
        """With hold_extra 0 every pull keeps its angle."""
        decide = thinned(lambda a, s: Action("pull", 10.0), 0.0, np.random.default_rng(0))
        assert {decide("ant", sense()) for _ in range(20)} == {Action("pull", 10.0)}

    def test_let_go_is_never_turned_into_a_hold(self) -> None:
        """Only pulls are thinned."""
        decide = thinned(lambda a, s: Action("let_go"), 1.0, np.random.default_rng(0))
        assert decide("ant", sense()).kind == "let_go"

    def test_hold_extra_outside_zero_to_one_is_refused(self) -> None:
        """A probability above 1 is a programming error."""
        with pytest.raises(ValueError):
            thinned(lambda a, s: Action("hold"), 1.5, np.random.default_rng(0))


class TestCounted:
    """Test suite for counted."""

    def test_counts_each_kind_chosen(self) -> None:
        """The tally holds one count per decision, by kind."""
        tally: Counter[str] = Counter()
        decide = counted(lambda a, s: Action("hold"), tally)
        for _ in range(3):
            decide("ant", sense())
        assert tally == Counter({"hold": 3})


class TestArm:
    """Test suite for Arm defaults."""

    def test_defaults_match_the_step7_colonies(self) -> None:
        """The default arm is step 7's setting: 30 agents, 1 s turns, 900 s, no thinning."""
        arm = Arm("base")
        assert (arm.agents, arm.turn_seconds, arm.horizon_seconds, arm.hold_extra, arm.informed_seconds) == (
            30, 1.0, 900.0, 0.0, None)
