"""
Draw ants as ant shapes for videos.

An ant grips the load with its jaws, so its head sits at its site on the load
and its body points the way it pulls: head, thorax and abdomen in a row, six
legs from the thorax, two antennae from the head. Shapes are returned as plain
coordinates so a caller can draw hundreds of ants in two collections per
frame. Drawing never touches the simulation.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

#: Body parts along the ant's axis, as fractions of its length: (centre, half-length, half-width).
PARTS = ((0.13, 0.12, 0.09), (0.37, 0.13, 0.06), (0.73, 0.27, 0.14))
#: Legs: where they leave the thorax (fraction of length) and their angle from the axis, degrees.
LEGS = ((0.30, 55.0), (0.37, 90.0), (0.44, 125.0))
LEG_LENGTH = 0.32


def _ellipse(centre: NDArray[np.float64], axis: NDArray[np.float64], side: NDArray[np.float64],
             along: float, across: float, points: int = 12) -> list[tuple[float, float]]:
    """Return an ellipse's outline around a centre, stretched along an axis."""
    angles = np.linspace(0, 2 * math.pi, points, endpoint=False)
    return [tuple(map(float, centre + along * math.cos(a) * axis + across * math.sin(a) * side))  # type: ignore[misc]
            for a in angles]


def ant_shapes(sites: NDArray[np.float64], directions: NDArray[np.float64],
               length: float = 0.3) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """
    Return the outlines and lines that draw a row of ants.

    Parameters
    ----------
    sites : NDArray[np.float64]
        Where each ant grips the load, one row per ant.
    directions : NDArray[np.float64]
        The unit direction each ant's body points (the way it pulls).
    length : float
        The ant's length; real carriers are about 3 mm (0.3 cm).

    Returns
    -------
    tuple[list, list]
        Body-part outlines (three per ant: head, thorax, abdomen) and line
        segments (eight per ant: six legs, then two antennae).
    """
    bodies: list[list[tuple[float, float]]] = []
    lines: list[list[tuple[float, float]]] = []
    for site, axis in zip(np.asarray(sites, dtype=np.float64), np.asarray(directions, dtype=np.float64),
                          strict=True):
        side = np.array([-axis[1], axis[0]])
        for centre, along, across in PARTS:
            bodies.append(_ellipse(site + centre * length * axis, axis, side, along * length, across * length))
        for at, angle in LEGS:
            root = site + at * length * axis
            for sign in (1.0, -1.0):
                a = math.radians(angle)
                way = math.cos(a) * axis + sign * math.sin(a) * side
                knee = root + 0.55 * LEG_LENGTH * length * way
                foot = knee + 0.45 * LEG_LENGTH * length * (way + 0.4 * axis) / np.linalg.norm(way + 0.4 * axis)
                lines.append([tuple(map(float, root)), tuple(map(float, knee)), tuple(map(float, foot))])  # type: ignore[list-item]
        for sign in (1.0, -1.0):
            root = site + 0.05 * length * axis + sign * 0.05 * length * side
            tip = site - 0.10 * length * axis + sign * 0.22 * length * side
            lines.append([tuple(map(float, root)), tuple(map(float, tip))])  # type: ignore[list-item]
    return bodies, lines
