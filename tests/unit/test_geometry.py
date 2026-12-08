"""
Unit tests for the board and load geometry.
"""

import math

import numpy as np
import pytest

from piano_movers.geometry import (
    ANT_LARGE,
    ANT_LARGE_LOAD,
    ANT_SIM_LARGE,
    HUMAN_LARGE_LOAD,
    Load,
    world_points,
)

pytestmark = pytest.mark.unit


class TestBoard:
    """Test suite for Board."""

    def test_d_cor_is_second_chamber_width(self) -> None:
        """The unit of distance is the gap between the first wall's right face and the second wall."""
        assert ANT_SIM_LARGE.d_cor == pytest.approx(19.16 - 12.92 - 0.29)

    def test_maze_points_sit_at_slit_tips(self) -> None:
        """M3 and M4 are the first slit's lower and upper tips."""
        points = ANT_LARGE.maze_points()
        assert points["M3"] == pytest.approx((13.02, (19.10 - 3.75) / 2))
        assert points["M4"] == pytest.approx((13.02, (19.10 + 3.75) / 2))


class TestLoad:
    """Test suite for Load."""

    def test_centroid_is_central_when_crossbars_match(self) -> None:
        """A load with equal crossbars balances at the bar's midpoint."""
        load = Load(length=10.0, width=1.0, long_bar=4.0, short_bar=4.0)
        assert load.centroid_offset() == pytest.approx(0.0)

    def test_centroid_leans_toward_long_crossbar(self) -> None:
        """The heavier long crossbar pulls the centre of mass toward the back."""
        assert ANT_LARGE_LOAD.centroid_offset() < 0

    def test_l2_is_on_front_face(self) -> None:
        """L2 sits on the short crossbar's outer face, half a length ahead of the bar's midpoint."""
        load = ANT_LARGE_LOAD
        assert load.body_points()["L2"][0] == pytest.approx(load.length / 2 - load.centroid_offset())

    def test_r_av_matches_paper_tables(self) -> None:
        """The periphery factor reproduces the 7.30 cm and 4.90 m of Table S1."""
        assert (round(ANT_LARGE_LOAD.r_av_paper(), 2), round(HUMAN_LARGE_LOAD.r_av_paper(), 2)) == (7.30, 4.90)

    def test_half_turn_swaps_front_and_back(self) -> None:
        """At theta = pi the short crossbar points toward -x."""
        points = world_points(ANT_LARGE_LOAD, 0.0, 0.0, math.pi)
        assert float(points["L2"][0]) < float(points["L5"][0])

    def test_world_points_broadcast_over_many_poses(self) -> None:
        """Arrays of poses give arrays of points."""
        points = world_points(ANT_LARGE_LOAD, np.zeros(5), np.zeros(5), np.linspace(0, 1, 5))
        assert points["L1"][0].shape == (5,)


class TestSkirt:
    """Test suite for the skirted loads of Table S2."""

    def test_skirt_grows_every_dimension(self) -> None:
        """The skirted large load is larger in every dimension than the plain one."""
        from piano_movers.geometry import ANT_SIM_LARGE_LOAD, ANT_SIM_LARGE_SKIRT_LOAD

        assert all(getattr(ANT_SIM_LARGE_SKIRT_LOAD, f) > getattr(ANT_SIM_LARGE_LOAD, f)
                   for f in ("length", "width", "long_bar", "short_bar"))
