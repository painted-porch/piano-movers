"""
Unit tests for the ant model of Supplementary Note 1.
"""

import math

import numpy as np
import pytest

from piano_movers.ants import (
    LARGE,
    SMALL,
    Colony,
    clip_to_normal,
    damping_carriers,
    equilibrium_carriers,
    order_parameter,
    puller_probability,
    sites_on_outline,
)
from piano_movers.geometry import ANT_SIM_LARGE_LOAD, ANT_SIM_SMALL_LOAD

pytestmark = pytest.mark.unit


class TestParameters:
    """Test suite for the published parameters and closed-form results."""

    def test_equilibrium_matches_table_s5_large(self) -> None:
        """Eq. 12 with Table S5's rates gives 64.62 carriers on the large load."""
        assert equilibrium_carriers(LARGE) == pytest.approx(64.62, abs=0.01)

    def test_equilibrium_matches_table_s5_small(self) -> None:
        """Eq. 12 gives 8.08 carriers on the small load."""
        assert equilibrium_carriers(SMALL) == pytest.approx(8.08, abs=0.01)

    def test_few_carriers_damp_like_a_full_load(self) -> None:
        """At or below a fifth of the sites, damping counts as if every site were taken (Eq. 3)."""
        assert damping_carriers(LARGE, 10) == LARGE.n_max

    def test_many_carriers_damp_by_their_number(self) -> None:
        """Above a fifth of the sites, damping counts the carriers."""
        assert damping_carriers(LARGE, 50) == 50

    def test_no_signal_gives_even_odds_of_pulling(self) -> None:
        """With no force felt, a forgetting ant becomes a puller half the time (Eq. 14)."""
        assert puller_probability(0.0, LARGE) == pytest.approx(0.5)


class TestSites:
    """Test suite for attachment sites on the load's outline."""

    def test_large_load_has_120_sites(self) -> None:
        """Table S5: 120 sites on the large load."""
        positions, _ = sites_on_outline(ANT_SIM_LARGE_LOAD, LARGE.n_max)
        assert len(positions) == 120

    def test_sites_are_about_three_millimetres_apart(self) -> None:
        """The spacing is the outline's length over the number of sites, about 0.26 cm."""
        positions, _ = sites_on_outline(ANT_SIM_SMALL_LOAD, SMALL.n_max)
        gaps = np.linalg.norm(np.diff(np.vstack([positions, positions[:1]]), axis=0), axis=1)
        assert gaps.max() < 0.3

    def test_normals_point_out_of_the_load(self) -> None:
        """A small step along each site's normal leaves the load."""
        from piano_movers.states import collides  # noqa: F401  (geometry helpers live there)

        positions, normals = sites_on_outline(ANT_SIM_LARGE_LOAD, LARGE.n_max)
        outside = positions + 0.05 * normals
        inside = [any(x0 < p[0] < x1 and y0 < p[1] < y1 for x0, y0, x1, y1 in ANT_SIM_LARGE_LOAD.body_parts())
                  for p in outside]
        assert not any(inside)


class TestPulling:
    """Test suite for pulling directions and alignment."""

    def test_wanted_direction_beyond_limit_is_clipped(self) -> None:
        """A wish to pull 90 degrees off the normal is clipped to 52 degrees."""
        assert clip_to_normal(math.pi / 2, LARGE) == pytest.approx(math.radians(52))

    def test_wanted_direction_inside_limit_is_kept(self) -> None:
        """A wish 30 degrees off the normal is kept."""
        assert clip_to_normal(math.radians(30), LARGE) == pytest.approx(math.radians(30))

    def test_aligned_pullers_have_order_one(self) -> None:
        """Pullers all pulling along the local motion give an order parameter of 1."""
        directions = np.array([[1.0, 0.0], [1.0, 0.0]])
        velocities = np.array([[2.0, 0.0], [0.5, 0.0]])
        assert order_parameter(directions, velocities) == pytest.approx(1.0)


class TestColony:
    """Test suite for the Gillespie-and-physics colony in open space."""

    def test_first_event_is_an_attachment(self) -> None:
        """With no carriers on the load, the only thing that can happen is an ant attaching."""
        colony = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=1)
        colony.next_event()
        assert colony.carriers() == 1

    def test_informed_pullers_move_the_load_toward_the_target(self) -> None:
        """In open space, ants that know the way move the load toward +x."""
        colony = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=2)
        x0 = colony.pose()[0]
        colony.run(20.0)
        assert colony.pose()[0] > x0


class TestPhysics:
    """Test suite for the load's motion under a fixed pull."""

    def test_steady_pull_reaches_the_damped_speed(self) -> None:
        """A fixed set of pullers moves the load at their total pull over the damping (Eq. 2 and 3)."""
        from piano_movers.ants import PULLER, _rotate

        colony = Colony(ANT_SIM_LARGE_LOAD, LARGE, seed=1)
        colony.role[:60] = PULLER
        colony._set_damping()
        pull = (LARGE.f0 * _rotate(colony.site_normal, colony.phi)[:60]).sum(axis=0)
        for _ in range(200):
            colony._push(0.005)
        expected = pull / (LARGE.gamma_lin * LARGE.f0 * 60)
        assert np.array(colony.body.linearVelocity) == pytest.approx(expected, rel=0.02, abs=1e-3)


class TestKeepSites:
    """Test suite for recording each site's role, for drawing."""

    def test_keep_sites_stores_one_snapshot_per_sample(self) -> None:
        """With keep_sites, there is one role-and-angle snapshot for every recorded sample."""
        colony = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=3, keep_sites=True)
        trace = colony.run(2.0).array()
        assert len(colony.sites) == len(trace)

    def test_keeping_sites_does_not_change_the_run(self) -> None:
        """Recording the sites leaves the run itself unchanged for the same seed."""
        plain = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=4).run(5.0).array()
        kept = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=4, keep_sites=True).run(5.0).array()
        assert np.array_equal(plain, kept, equal_nan=True)


class TestScale:
    """Test suite for the physics engine's length unit."""

    def test_small_load_defaults_to_millimetres(self) -> None:
        """Without a scale, the small load runs in millimetres (10 units per cm)."""
        assert Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=1).scale == 10.0

    def test_scale_can_be_set_to_centimetres(self) -> None:
        """A scale of 1 runs the small load in centimetres."""
        assert Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=1, scale=1.0).scale == 1.0

    def test_scale_does_not_change_open_space_speed_much(self) -> None:
        """In open space, with no walls for the skin to touch, the unit barely changes the motion."""
        mm = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=5).run(30.0).array()
        cm = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=5, scale=1.0).run(30.0).array()
        assert np.hypot(cm[:, 4], cm[:, 5]).mean() == pytest.approx(np.hypot(mm[:, 4], mm[:, 5]).mean(), rel=0.2)


class TestChoices:
    """Test suite for the options covering choices the paper's text leaves open."""

    def test_defaults_are_unchanged(self) -> None:
        """By default an ant is picked to switch in proportion to its rate, and a lifter keeps its angle."""
        colony = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=1)
        assert (colony.switch_pick, colony.lifter_faces_out) == ("rate", False)

    def test_lifters_face_out_when_asked(self) -> None:
        """With lifter_faces_out, every lifter's angle from the outward normal is zero."""
        from piano_movers.ants import LIFTER

        colony = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=6, lifter_faces_out=True)
        colony.run(60.0)
        assert np.all(colony.phi[colony.role == LIFTER] == 0.0)

    def test_uniform_switch_changes_the_run(self) -> None:
        """Picking the switching ant uniformly gives a different run from the same seed."""
        plain = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=7).run(60.0).array()
        uniform = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=7, switch_pick="uniform").run(60.0).array()
        assert not np.array_equal(plain, uniform, equal_nan=True)


class TestFinePath:
    """Test suite for path length summed at every physics step."""

    def test_fine_path_is_off_by_default(self) -> None:
        """Without fine_path_r_av, no fine path is kept."""
        assert Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=1).fine_path is None

    def test_fine_path_is_at_least_the_sampled_path(self) -> None:
        """Summing at every step can only add the wiggles that 0.1 s samples skip."""
        from piano_movers.states import path_length

        colony = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=8, fine_path_r_av=0.92)
        rows = colony.run(30.0).array()
        coarse = path_length(rows[:, 1:4], 0.92, 1.0)
        assert colony.fine_path is not None and colony.fine_path >= coarse - 1e-9

    def test_fine_path_does_not_change_the_run(self) -> None:
        """Keeping a fine path leaves the motion unchanged for the same seed."""
        plain = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=9).run(10.0).array()
        fine = Colony(ANT_SIM_SMALL_LOAD, SMALL, seed=9, fine_path_r_av=0.92).run(10.0).array()
        assert np.array_equal(plain, fine, equal_nan=True)
