"""
The puzzle board and the T-shaped load of Dreyer et al. (PNAS, December 2024), as plain geometry.

Every length comes from the paper's Supplementary Tables S1 (experiments) and
S2 (simulations). Names follow Supplementary Fig. S1a:

- The arena runs along x from 0 to the exit side and along y from 0 to
  ``breadth``. Two walls of thickness ``wall`` have their left faces at
  x = ``slit1`` and x = ``slit2``; each has one centred gap ``exit`` wide.
- Maze points M1 to M4 are the tips of the slit walls: M4 (upper) and M3
  (lower) at the first slit, M1 (upper) and M2 (lower) at the second.
- The load is a bar ``length`` long and ``width`` thick, with the long
  crossbar across its back end and the short crossbar across its front end.
  Load points L1 to L3 lie on the short crossbar's outer face (top, middle,
  bottom) and L6 to L4 on the long crossbar's outer face (top, middle,
  bottom), as drawn in Fig. S1a.
- A pose is (x, y, theta): the load's centre of mass and its angle, with
  theta = 0 pointing the short crossbar toward +x (the exit).

No physics here: just shapes, points and poses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Board:
    """
    One arena: its breadth, its two slit walls and the gap in each.

    Parameters
    ----------
    name : str
        A label such as ``"ant large (sim)"``.
    unit : str
        ``"cm"`` or ``"m"``.
    breadth : float
        The arena's extent along y.
    exit : float
        The width of the gap in each slit wall.
    slit1, slit2 : float
        The x of each slit wall's left face.
    wall : float
        The thickness of the slit walls.
    """

    name: str
    unit: str
    breadth: float
    exit: float
    slit1: float
    slit2: float
    wall: float

    @property
    def d_cor(self) -> float:
        """Return the width of the second chamber, the paper's unit of distance."""
        return self.slit2 - (self.slit1 + self.wall)

    @property
    def gap_low(self) -> float:
        """Return the y of the lower edge of each slit's gap."""
        return (self.breadth - self.exit) / 2

    @property
    def gap_high(self) -> float:
        """Return the y of the upper edge of each slit's gap."""
        return (self.breadth + self.exit) / 2

    def maze_points(self) -> dict[str, tuple[float, float]]:
        """
        Return the slit tips M1 to M4.

        Returns
        -------
        dict[str, tuple[float, float]]
            Each point as (x, y), at the left face of its wall.
        """
        return {"M1": (self.slit2, self.gap_high), "M2": (self.slit2, self.gap_low),
                "M3": (self.slit1, self.gap_low), "M4": (self.slit1, self.gap_high)}

    def walls(self, x_max: float) -> list[tuple[float, float, float, float]]:
        """
        Return the four slit-wall pieces as rectangles.

        Parameters
        ----------
        x_max : float
            Unused by the slit walls; kept so callers can treat the outer
            boundary the same way.

        Returns
        -------
        list[tuple[float, float, float, float]]
            Each as (x0, y0, x1, y1). The outer boundary (y = 0, y = breadth
            and x = 0) is handled by the caller as the edge of the region.
        """
        del x_max
        pieces = []
        for x in (self.slit1, self.slit2):
            pieces.append((x, 0.0, x + self.wall, self.gap_low))
            pieces.append((x, self.gap_high, x + self.wall, self.breadth))
        return pieces


@dataclass(frozen=True)
class Load:
    """
    The T-shaped load: a bar with a long crossbar at the back and a short one at the front.

    Parameters
    ----------
    length : float
        The bar's length, outer face to outer face.
    width : float
        The thickness of the bar and of both crossbars.
    long_bar : float
        The long crossbar's length.
    short_bar : float
        The short crossbar's length.
    """

    length: float
    width: float
    long_bar: float
    short_bar: float

    def parts(self) -> list[tuple[float, float, float, float]]:
        """
        Return the three rectangles that make the load, in the bar's own frame.

        Returns
        -------
        list[tuple[float, float, float, float]]
            (x0, y0, x1, y1) for the bar, the long crossbar and the short
            crossbar, with the bar's midpoint at the origin and the short
            crossbar toward +x.
        """
        half, w = self.length / 2, self.width
        return [(-half, -w / 2, half, w / 2),
                (-half, -self.long_bar / 2, -half + w, self.long_bar / 2),
                (half - w, -self.short_bar / 2, half, self.short_bar / 2)]

    def centroid_offset(self) -> float:
        """
        Return where the centre of mass sits along the bar, for a load of even density.

        Returns
        -------
        float
            The x of the centre of mass in the bar's frame (negative: toward
            the long crossbar). The overlaps between bar and crossbars are
            counted once.
        """
        w, half = self.width, self.length / 2
        bar = self.length * w
        back = (self.long_bar - w) * w
        front = (self.short_bar - w) * w
        centre = (back * (-half + w / 2) + front * (half - w / 2)) / (bar + back + front)
        return float(centre)

    def body_parts(self) -> list[tuple[float, float, float, float]]:
        """
        Return the three rectangles with the centre of mass at the origin.

        Returns
        -------
        list[tuple[float, float, float, float]]
            As :meth:`parts`, shifted so the centre of mass is at (0, 0).
        """
        c = self.centroid_offset()
        return [(x0 - c, y0, x1 - c, y1) for x0, y0, x1, y1 in self.parts()]

    def body_points(self) -> dict[str, tuple[float, float]]:
        """
        Return the load points L1 to L6 in the body frame (centre of mass at the origin).

        Returns
        -------
        dict[str, tuple[float, float]]
            L1, L2, L3 on the short crossbar's outer face (top, middle,
            bottom); L6, L5, L4 on the long crossbar's outer face.
        """
        c, half = self.centroid_offset(), self.length / 2
        front, back = half - c, -half - c
        return {"L1": (front, self.short_bar / 2), "L2": (front, 0.0), "L3": (front, -self.short_bar / 2),
                "L6": (back, self.long_bar / 2), "L5": (back, 0.0), "L4": (back, -self.long_bar / 2)}

    def r_av_paper(self) -> float:
        """
        Return the paper's average periphery distance, used to weigh rotation in path length.

        Returns
        -------
        float
            0.76791 times the load's length, the factor the authors' code
            uses for this load and which reproduces every rav in Tables S1
            and S2 (7.30 cm for the 9.5 cm load).
        """
        return 0.76791 * self.length


def world_points(load: Load, x: Array | float, y: Array | float,
                 theta: Array | float) -> dict[str, tuple[Array, Array]]:
    """
    Return the load points L1 to L6 for one pose or many.

    Parameters
    ----------
    load : Load
        The load.
    x, y, theta : array or float
        Pose or poses of the centre of mass; arrays must broadcast together.

    Returns
    -------
    dict[str, tuple[Array, Array]]
        Each point's world x and y.
    """
    cos, sin = np.cos(theta), np.sin(theta)
    out = {}
    for name, (bx, by) in load.body_points().items():
        out[name] = (np.asarray(x + bx * cos - by * sin), np.asarray(y + bx * sin + by * cos))
    return out


def polygon(rect: tuple[float, float, float, float], x: float, y: float,
            theta: float) -> Array:
    """
    Return the four corners of a body-frame rectangle placed at a pose.

    Parameters
    ----------
    rect : tuple[float, float, float, float]
        (x0, y0, x1, y1) in the body frame.
    x, y, theta : float
        The pose.

    Returns
    -------
    Array
        A 4 by 2 array of corners, counter-clockwise.
    """
    x0, y0, x1, y1 = rect
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return np.asarray(corners @ rot.T + np.array([x, y]))


#: Supplementary Table S2, simulated ants, without the "skirt" (cm).
ANT_SIM_SMALL = Board("ant small (sim)", "cm", 2.410, 0.470, 1.615, 2.395, 0.028)
ANT_SIM_SMALL_LOAD = Load(length=1.19, width=0.065, long_bar=0.565, short_bar=0.265)
ANT_SIM_LARGE = Board("ant large (sim)", "cm", 19.210, 3.690, 12.920, 19.160, 0.290)
ANT_SIM_LARGE_LOAD = Load(length=9.59, width=0.59, long_bar=4.59, short_bar=2.19)
#: Supplementary Table S2, simulated ants, "with skirt": the load grown by a thin rim standing in for the
#: ants' bodies (10% of an ant's length), which the paper uses for its finite-size corrected simulations.
ANT_SIM_SMALL_SKIRT_LOAD = Load(length=1.2137, width=0.0887, long_bar=0.5887, short_bar=0.2887)
ANT_SIM_LARGE_SKIRT_LOAD = Load(length=9.6137, width=0.6137, long_bar=4.6137, short_bar=2.2370)

#: Supplementary Table S1, the boards of the experiments.
ANT_SMALL = Board("ant small", "cm", 2.39, 0.47, 1.63, 2.36, 0.03)
ANT_SMALL_LOAD = Load(length=1.19, width=0.09, long_bar=0.58, short_bar=0.29)
ANT_LARGE = Board("ant large", "cm", 19.10, 3.75, 13.02, 18.85, 0.25)
ANT_LARGE_LOAD = Load(length=9.50, width=0.73, long_bar=4.65, short_bar=2.35)
HUMAN_SMALL = Board("human small", "m", 3.30, 0.70, 2.23, 3.29, 0.10)
HUMAN_SMALL_LOAD = Load(length=1.56, width=0.12, long_bar=0.80, short_bar=0.40)
HUMAN_MEDIUM = Board("human medium", "m", 6.39, 1.13, 4.41, 6.57, 0.10)
HUMAN_MEDIUM_LOAD = Load(length=3.18, width=0.23, long_bar=1.59, short_bar=0.80)
HUMAN_LARGE = Board("human large", "m", 12.57, 2.17, 9.06, 13.30, 0.10)
HUMAN_LARGE_LOAD = Load(length=6.38, width=0.51, long_bar=3.20, short_bar=1.58)
