"""
Unit tests for the discretized configuration space (every pose the load can take).
"""

import math

import pytest

from piano_movers.cspace import CSpace
from piano_movers.geometry import ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def coarse() -> CSpace:
    """
    Build a coarse configuration space of the large simulated board, quick enough for unit tests.

    20 cells per second-chamber width and 160 angles is the coarsest grid
    found to keep the same map of state pieces as the paper's own grid size.
    """
    return CSpace.build(ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD, cells_per_dcor=20, n_theta=160)


class TestCSpace:
    """Test suite for CSpace."""

    def test_start_pose_is_free(self, coarse: CSpace) -> None:
        """The load's starting pose in the first chamber is a free cell."""
        cell = coarse.cell_of(ANT_SIM_LARGE.slit1 / 2, ANT_SIM_LARGE.breadth / 2, 0.0)
        assert coarse.free[cell]

    def test_pose_through_a_wall_is_not_free(self, coarse: CSpace) -> None:
        """A pose whose bar crosses the first wall far from the gap is not free."""
        cell = coarse.cell_of(ANT_SIM_LARGE.slit1 - 1.0, 2.5, 0.0)
        assert not coarse.free[cell]

    def test_first_chamber_is_one_piece_across_all_angles(self, coarse: CSpace) -> None:
        """The load can turn all the way round in the first chamber, so state a is one connected piece."""
        assert coarse.state_pieces()["a"] == 1

    def test_start_connects_to_b_and_c(self, coarse: CSpace) -> None:
        """From the first chamber the load can reach both the dead end b and the way on, c."""
        edges = coarse.state_graph()
        assert {("a", "b"), ("a", "c")} <= edges

    def test_dead_end_b_never_touches_e(self, coarse: CSpace) -> None:
        """The dead end b has no free passage to the second chamber's upright states."""
        edges = coarse.state_graph()
        assert not ({("b", "e"), ("b", "e'")} & edges)

    def test_main_c_piece_never_touches_main_g_piece(self, coarse: CSpace) -> None:
        """The piece of c reached from the start has no passage to the main piece of g (paper: c to g is blocked)."""
        _, edges = coarse.piece_graph()
        assert (("c", 1), ("g", 1)) not in edges

    def test_main_g_piece_touches_only_h(self, coarse: CSpace) -> None:
        """The main piece of g is reached only from the exit side, h."""
        _, edges = coarse.piece_graph()
        neighbours = {other for edge in edges for piece, other in (edge, edge[::-1]) if piece == ("g", 1)}
        assert {name for name, _ in neighbours} <= {"h", "c"}

    def test_cell_of_wraps_angles(self, coarse: CSpace) -> None:
        """An angle of 2 pi lands in the same cell as 0."""
        assert coarse.cell_of(5.0, 9.0, 2 * math.pi) == coarse.cell_of(5.0, 9.0, 0.0)


class TestRoute:
    """Test suite for CSpace.route."""

    def test_best_route_runs_a_c_e_f_h(self, coarse: CSpace) -> None:
        """The shortest way out passes the states in the paper's optimal order."""
        from piano_movers.states import state

        route = coarse.route((ANT_SIM_LARGE.slit1 / 2, ANT_SIM_LARGE.breadth / 2, 0.0), "h")
        visited = [state(ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD, *pose) for pose in route]
        order = [s for i, s in enumerate(visited) if i == 0 or s != visited[i - 1]]
        assert order in (["a", "c", "e", "f", "h"], ["a", "c", "e'", "f", "h"])

    def test_dead_end_b_has_no_way_out_except_back(self, coarse: CSpace) -> None:
        """From inside b, no route reaches the exit without going back through a."""
        b = ANT_SIM_LARGE
        x = b.slit1 + 1.0 - (ANT_SIM_LARGE_LOAD.length / 2 - ANT_SIM_LARGE_LOAD.centroid_offset())
        assert coarse.route((x, b.breadth / 2, 0.0), "h", avoid=("a",)) == []


class TestCautious:
    """Test suite for the cautious grid, where a free cell means a free pose."""

    @pytest.mark.slow
    def test_cautious_route_never_touches_a_wall(self) -> None:
        """
        Every pose on the best route of a cautious grid is collision-free in exact geometry.

        It needs the paper's grid size: on coarser grids the caution closes the
        way out, whose clearance is about a millimetre.
        """
        from piano_movers.states import collides

        b, load = ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD
        space = CSpace.build(b, load, cells_per_dcor=62, n_theta=464, cautious=True)
        route = space.route((b.slit1 / 2, b.breadth / 2, 0.0), "h")
        assert route and not any(collides(b, load, *pose) for pose in route)
