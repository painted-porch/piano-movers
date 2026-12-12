"""
Score a load pose the way Dreyer et al. (PNAS, December 2024) score it.

- :func:`state` names the part of the puzzle a pose is in (Supplementary
  Table S3): a (start chamber), b (dead end, short crossbar through the first
  slit), c (long crossbar through the first slit), e and e' (upright in the
  second chamber), f (short crossbar through the second slit), g (long
  crossbar through the second slit) and h (out).
- :func:`region` names the transition region a pose is in, if any: the part
  of a state next to a state it is not connected to. Entering one counts as a
  failed attempt to make that move.
- :func:`collides` says whether a pose overlaps a wall or leaves the arena.
- :func:`path_length` measures a trajectory in units of the second chamber's
  width (main text, Eq. 2).

Two readings of Table S3 are this module's own and are recorded as
deviations: state g is not listed in the table, so it is taken as the mirror
of f (long crossbar past the second slit, short crossbar still in the second
chamber), as Fig. S1e draws it; and the region c_g's threshold is read as
0.7 of the way across the second chamber, 0.7 (xM2 - xM3) + xM3, because the
printed 0.7 (xM3 - xM2) + xM3 lies left of the first slit and would hold for
every pose in c.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from piano_movers.geometry import Board, Load, polygon, world_points

STATES = ("a", "b", "c", "e", "e'", "f", "g", "h")


def wrap(theta: float) -> float:
    """
    Return an angle wrapped into (-pi, pi].

    Parameters
    ----------
    theta : float
        Any angle in radians.

    Returns
    -------
    float
        The same direction, between -pi (excluded) and pi.
    """
    wrapped = math.atan2(math.sin(theta), math.cos(theta))
    return math.pi if wrapped == -math.pi else wrapped


def state_arrays(board: Board, load: Load, x: NDArray[np.float64], y: NDArray[np.float64],
                 theta: NDArray[np.float64]) -> NDArray[np.int8]:
    """
    Return the state of many poses at once, as indexes into :data:`STATES`.

    Parameters
    ----------
    board : Board
        The arena.
    load : Load
        The load.
    x, y, theta : NDArray[np.float64]
        Poses; the three arrays must broadcast together.

    Returns
    -------
    NDArray[np.int8]
        The index of each pose's state in :data:`STATES`, or -1 for a pose
        that matches no state's condition.
    """
    p = world_points(load, x, y, theta)
    m3, m2 = board.slit1, board.slit2
    x2, x4, x5, x6 = p["L2"][0], p["L4"][0], p["L5"][0], p["L6"][0]
    y2, y5 = p["L2"][1], p["L5"][1]
    l2_mid = (m3 < x2) & (x2 < m2)
    l5_mid = (m3 < x5) & (x5 < m2)
    conditions = [
        (x2 < m3) & ((x6 < m3) | (x4 < m3)),            # a
        (m3 < x2) & (x6 < m3) & (x4 < m3),              # b
        (x2 < m3) & (m3 < x4) & (m3 < x6),              # c
        l2_mid & l5_mid & (y2 > y5),                    # e
        l2_mid & l5_mid & (y2 < y5),                    # e'
        (m2 < x2) & l5_mid,                             # f
        (m2 < x5) & l2_mid,                             # g (mirror of f; not in Table S3)
        (m2 < x2) & (m2 < x5),                          # h
    ]
    shape = np.broadcast(x, y, theta).shape
    out = np.full(shape, -1, dtype=np.int8)
    for index in range(len(conditions) - 1, -1, -1):
        out = np.where(np.broadcast_to(conditions[index], shape), np.int8(index), out)
    return out


def state(board: Board, load: Load, x: float, y: float, theta: float) -> str | None:
    """
    Return the state one pose is in.

    Parameters
    ----------
    board : Board
        The arena.
    load : Load
        The load.
    x, y, theta : float
        The pose of the load's centre of mass.

    Returns
    -------
    str or None
        One of :data:`STATES`, or ``None`` when no condition matches.
    """
    index = int(state_arrays(board, load, np.array(x), np.array(y), np.array(theta)))
    return None if index < 0 else STATES[index]


def region(board: Board, load: Load, x: float, y: float, theta: float) -> str | None:
    """
    Return the transition region one pose is in, if any (Supplementary Table S3).

    Parameters
    ----------
    board : Board
        The arena.
    load : Load
        The load.
    x, y, theta : float
        The pose.

    Returns
    -------
    str or None
        ``"b_e"``, ``"b'_e"``, ``"b_f1"``, ``"b_f2"``, ``"c_g"``, ``"e_b"``,
        ``"e'_b"``, ``"e_g"`` or ``"e'_g"``, or ``None``. The region's own
        name says which state it belongs to and which state is being tried.
    """
    where = state(board, load, x, y, theta)
    p = {k: (float(v[0]), float(v[1])) for k, v in world_points(load, x, y, theta).items()}
    m = board.maze_points()
    angle = wrap(theta)
    m2, m3 = m["M2"][0], m["M3"][0]
    if where == "b":
        if p["L1"][1] > m["M4"][1] and angle > 0.5:
            return "b_e"
        if p["L3"][1] < m["M3"][1] and angle < -0.5:
            return "b'_e"
        if p["L1"][0] > m2 and p["L3"][0] > m2:
            return "b_f1" if y > (m["M3"][1] + m["M4"][1]) / 2 else "b_f2"
    if where == "c" and min(p["L4"][0], p["L6"][0]) > 0.7 * (m2 - m3) + m3:
        return "c_g"
    if where == "e":
        if p["L6"][0] < m3:
            return "e_b"
        if p["L4"][0] > m2:
            return "e_g"
    if where == "e'":
        if p["L4"][0] < m3:
            return "e'_b"
        if p["L6"][0] > m2:
            return "e'_g"
    return None


def _separated(a: NDArray[np.float64], b: NDArray[np.float64]) -> bool:
    """Return whether two convex polygons have a separating axis (they do not overlap)."""
    for poly in (a, b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() + 1e-12 or pb.max() <= pa.min() + 1e-12:
                return True
    return False


def collides(board: Board, load: Load, x: float, y: float, theta: float) -> bool:
    """
    Return whether a pose overlaps a slit wall or reaches outside the arena.

    Parameters
    ----------
    board : Board
        The arena. Its outer edges are y = 0, y = breadth and x = 0; it is
        open toward +x past the second wall.
    load : Load
        The load.
    x, y, theta : float
        The pose.

    Returns
    -------
    bool
        ``True`` when any part of the load overlaps a wall or leaves the
        arena. Touching is not overlapping.
    """
    pieces = [polygon(rect, x, y, theta) for rect in load.body_parts()]
    for piece in pieces:
        if piece[:, 0].min() < 0 or piece[:, 1].min() < 0 or piece[:, 1].max() > board.breadth:
            return True
    for x0, y0, x1, y1 in board.walls(0.0):
        wall = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if any(not _separated(piece, wall) for piece in pieces):
            return True
    return False


def path_length(poses: NDArray[np.float64], r_av: float, d_cor: float) -> float:
    """
    Return a trajectory's length in units of the second chamber's width (main text, Eq. 2).

    Parameters
    ----------
    poses : NDArray[np.float64]
        An N by 3 array of (x, y, theta), in time order.
    r_av : float
        The load's average periphery distance, which turns rotation into distance.
    d_cor : float
        The second chamber's width.

    Returns
    -------
    float
        The sum over steps of sqrt(dx^2 + dy^2 + (r_av dtheta)^2), divided by
        d_cor. Angles are unwrapped first, so crossing theta = pi is not a jump.
    """
    theta = np.unwrap(poses[:, 2])
    steps = np.sqrt(np.diff(poses[:, 0]) ** 2 + np.diff(poses[:, 1]) ** 2 + (r_av * np.diff(theta)) ** 2)
    return float(steps.sum() / d_cor)


def fully_out(board: Board, load: Load, x: float, y: float, theta: float) -> bool:
    """
    Return whether every part of the load is past the second wall's far face.

    The paper's state h only asks that both crossbars' middles be past the
    second wall, so a load in h can still sit in the gap. This is the stricter
    finish a video should end on.

    Parameters
    ----------
    board, load : Board, Load
        The puzzle.
    x, y, theta : float
        The pose.

    Returns
    -------
    bool
        ``True`` when the smallest x of any corner of the load is beyond
        ``slit2 + wall``.
    """
    far = board.slit2 + board.wall
    return all(float(polygon(rect, x, y, theta)[:, 0].min()) > far for rect in load.body_parts())
