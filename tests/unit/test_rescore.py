"""
Unit tests for scoring an answer by rebuilding its moment in the simulator.
"""

import pytest

from piano_movers.ants import EMPTY, PULLER, SMALL, Params
from piano_movers.geometry import ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD
from piano_movers.rescore import depth, one_second

pytestmark = pytest.mark.unit

BOARD, LOAD = ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD
PLACES = 15


@pytest.fixture
def params() -> Params:
    """Return the small condition's ant parameters."""
    return SMALL


def moment(roles: list[int], phi: list[float]) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Return a still load in the start chamber, the turn's roles and pulls, and what place 0's ant saw."""
    pose = {"x": BOARD.slit1 / 2, "y": BOARD.breadth / 2, "theta": 0.0}
    sense = {"place": 0, "view": {"load": {"speed_mm_s": 0.0, "moving_toward_deg": None, "turning_deg_s": 0.0}}}
    return pose, {**pose, "roles": roles, "phi": phi}, sense


class TestOneSecond:
    """Test suite for one_second."""

    def test_still_load_with_nobody_pulling_stays_put(self, params: Params) -> None:
        """With the load still and the probed ant only holding on, nothing moves (beyond float32 rounding)."""
        before, after, sense = moment([EMPTY] * PLACES, [0.0] * PLACES)
        x, y, _ = one_second(BOARD, LOAD, params, before, after, sense, ["hold", 0.0])
        assert abs(x - before["x"]) + abs(y - before["y"]) < 1e-6

    def test_a_pull_moves_the_load(self, params: Params) -> None:
        """The probed ant pulling straight out moves the load."""
        before, after, sense = moment([PULLER] + [EMPTY] * (PLACES - 1), [0.0] * PLACES)
        x, y, _ = one_second(BOARD, LOAD, params, before, after, sense, ["pull", 0.0])
        assert abs(x - before["x"]) + abs(y - before["y"]) > 0.0


class TestDepth:
    """Test suite for depth."""

    def test_load_further_toward_the_nest_is_deeper(self) -> None:
        """Moving the load toward the first wall makes its tip deeper (less negative or more positive)."""
        y = BOARD.breadth / 2
        assert depth(BOARD, LOAD, (BOARD.slit1, y, 0.0)) > depth(BOARD, LOAD, (BOARD.slit1 / 2, y, 0.0))
