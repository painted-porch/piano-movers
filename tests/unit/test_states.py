"""
Unit tests for scoring load poses: states, transition regions, collisions and path length.
"""

import math

import numpy as np
import pytest

from piano_movers.geometry import ANT_LARGE, ANT_LARGE_LOAD
from piano_movers.states import collides, path_length, region, state

pytestmark = pytest.mark.unit

B, L = ANT_LARGE, ANT_LARGE_LOAD
MID = B.breadth / 2
CHAMBER2 = B.slit1 + B.wall + B.d_cor / 2


class TestState:
    """Test suite for state (Supplementary Table S3)."""

    def test_start_is_state_a(self) -> None:
        """The starting pose, load in the first chamber pointing at the exit, is state a."""
        assert state(B, L, B.slit1 / 2, MID, 0.0) == "a"

    def test_short_crossbar_through_first_slit_is_state_b(self) -> None:
        """Pushing the short crossbar through the first slit with the long one behind is the dead end b."""
        x = B.slit1 + 1.0 - (L.length / 2 - L.centroid_offset())
        assert state(B, L, x, MID, 0.0) == "b"

    def test_long_crossbar_through_first_slit_is_state_c(self) -> None:
        """Turned around with the long crossbar past the first slit is state c."""
        x = B.slit1 + 1.0 + (-L.length / 2 - L.centroid_offset())
        assert state(B, L, x, MID, math.pi) == "c"

    def test_upright_in_second_chamber_is_state_e(self) -> None:
        """Standing upright in the second chamber, short crossbar on top, is state e."""
        assert state(B, L, CHAMBER2, MID, math.pi / 2) == "e"

    def test_upside_down_in_second_chamber_is_state_e_prime(self) -> None:
        """Short crossbar at the bottom in the second chamber is state e'."""
        assert state(B, L, CHAMBER2, MID, -math.pi / 2) == "e'"

    def test_short_crossbar_through_second_slit_is_state_f(self) -> None:
        """Short crossbar past the second slit, long crossbar still in the second chamber, is state f."""
        assert state(B, L, B.slit2 - 1.0, MID, 0.0) == "f"

    def test_long_crossbar_through_second_slit_is_state_g(self) -> None:
        """The mirror of f, long crossbar out first, is state g."""
        assert state(B, L, B.slit2 + 0.5, MID, math.pi) == "g"

    def test_both_crossbars_past_second_slit_is_state_h(self) -> None:
        """The load fully past the second slit is the goal state h."""
        assert state(B, L, B.slit2 + 8.0, MID, 0.0) == "h"


class TestRegion:
    """Test suite for transition regions (Supplementary Table S3)."""

    def test_tilted_up_in_b_is_region_b_e(self) -> None:
        """In b, tilted up with L1 above the first slit's upper tip, the load is trying to reach e."""
        x = B.slit1 + 1.0 - (L.length / 2 - L.centroid_offset())
        assert region(B, L, x, MID + 1.0, 0.6) == "b_e"

    def test_start_has_no_region(self) -> None:
        """The start pose is in no transition region."""
        assert region(B, L, B.slit1 / 2, MID, 0.0) is None


class TestCollides:
    """Test suite for collides."""

    def test_start_is_free(self) -> None:
        """The starting pose touches nothing."""
        assert not collides(B, L, B.slit1 / 2, MID, 0.0)

    def test_crossbar_in_wall_collides(self) -> None:
        """A load pushed into the first wall away from the gap collides."""
        assert collides(B, L, B.slit1 - 2.0, 3.0, 0.0)

    def test_load_outside_arena_collides(self) -> None:
        """A load hanging over the arena's lower edge collides."""
        assert collides(B, L, B.slit1 / 2, 0.5, 0.0)


class TestPathLength:
    """Test suite for path_length (main text, Eq. 2)."""

    def test_straight_move_of_one_d_cor_is_one(self) -> None:
        """Moving one second-chamber width without turning is a path length of 1."""
        poses = np.array([[0.0, 0.0, 0.0], [B.d_cor, 0.0, 0.0]])
        assert path_length(poses, L.r_av_paper(), B.d_cor) == pytest.approx(1.0)

    def test_full_turn_counts_periphery_distance(self) -> None:
        """Turning once around in place counts 2 pi times rav, in units of d_cor."""
        poses = np.column_stack([np.zeros(101), np.zeros(101), np.linspace(0, 2 * math.pi, 101)])
        expected = 2 * math.pi * L.r_av_paper() / B.d_cor
        assert path_length(poses, L.r_av_paper(), B.d_cor) == pytest.approx(expected)


class TestFullyOut:
    """Test suite for fully_out: every part of the load past the second wall."""

    def test_state_h_can_still_be_in_the_gap(self) -> None:
        """A pose in state h whose back crossbar is still in the gap is not fully out."""
        from piano_movers.states import fully_out

        x = B.slit2 + 0.05 + (L.length / 2 + L.centroid_offset())
        assert state(B, L, x, MID, 0.0) == "h" and not fully_out(B, L, x, MID, 0.0)

    def test_load_beyond_the_wall_is_fully_out(self) -> None:
        """A load whose every corner is past the second wall's far face is fully out."""
        from piano_movers.states import fully_out

        assert fully_out(B, L, B.slit2 + B.wall + L.length, MID, 0.3)
