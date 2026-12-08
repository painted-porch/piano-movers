"""
Unit tests for drawing ants as ant shapes.
"""

import numpy as np
import pytest

from piano_movers.drawing import ant_shapes

pytestmark = pytest.mark.unit


class TestAntShapes:
    """Test suite for ant_shapes."""

    def test_each_ant_has_head_thorax_and_abdomen(self) -> None:
        """Every ant is drawn as three body parts."""
        bodies, _ = ant_shapes(np.zeros((4, 2)), np.tile([1.0, 0.0], (4, 1)))
        assert len(bodies) == 12

    def test_each_ant_has_six_legs_and_two_antennae(self) -> None:
        """Every ant has eight thin lines: six legs and two antennae."""
        _, lines = ant_shapes(np.zeros((3, 2)), np.tile([0.0, 1.0], (3, 1)))
        assert len(lines) == 24

    def test_body_reaches_one_ant_length_along_the_pull(self) -> None:
        """The abdomen's tip is one ant length from the grip, in the pulling direction."""
        bodies, _ = ant_shapes(np.array([[1.0, 2.0]]), np.array([[0.0, 1.0]]), length=0.3)
        tip = max(point[1] for part in bodies for point in part)
        assert tip == pytest.approx(2.3, abs=0.01)
