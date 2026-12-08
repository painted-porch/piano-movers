"""
The configuration space of the puzzle: every pose of the load, on a grid, free or blocked.

A pose is (x, y, theta). For each angle on the grid, the poses where the
load overlaps a wall or leaves the arena are found at once by correlating a
picture of the walls with a picture of the load at that angle (both drawn on
the same square cells). Free poses are then labelled with the paper's states
(:mod:`piano_movers.states`), split into connected pieces (theta wraps round,
so an angle just under 2 pi touches an angle of 0), and searched for routes.

This is the paper's "discretized configuration space" (Materials and
Methods). Its grid sizes, for example (300, 193, 464) for the large simulated
board, are matched by choosing ``cells_per_dcor`` and ``n_theta``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal, sparse
from scipy.sparse import csgraph

from piano_movers.geometry import Board, Load
from piano_movers.states import STATES, state_arrays

#: Label of a blocked cell.
BLOCKED = -2
#: Label of a free cell that matches no state.
UNNAMED = -1


@dataclass
class CSpace:
    """
    A discretized configuration space.

    Attributes
    ----------
    board, load : Board, Load
        What it was built from.
    xs, ys, thetas : NDArray[np.float64]
        The cell centres along each axis.
    free : NDArray[np.bool_]
        ``free[k, j, i]`` is True when the pose (xs[i], ys[j], thetas[k]) is free.
    labels : NDArray[np.int8]
        The state index of each cell (see :data:`STATES`), or ``UNNAMED`` or ``BLOCKED``.
    """

    board: Board
    load: Load
    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    thetas: NDArray[np.float64]
    free: NDArray[np.bool_]
    labels: NDArray[np.int8]
    _pieces: NDArray[np.int32] | None = field(default=None, repr=False)

    @classmethod
    def build(cls, board: Board, load: Load, cells_per_dcor: int = 60, n_theta: int = 360,
              cautious: bool = False) -> CSpace:
        """
        Build the configuration space of one board and load.

        Parameters
        ----------
        board, load : Board, Load
            The puzzle.
        cells_per_dcor : int
            Cells across the second chamber's width; sets the x and y spacing.
        n_theta : int
            Cells around a full turn.
        cautious : bool
            When True, the load is drawn larger by half a cell's diagonal plus
            the distance its farthest point sweeps in half an angle step, so a
            free cell is free for every pose inside it (up to the rotation
            sweep). When False, cells are judged at their centres, as a
            plain grid does.

        Returns
        -------
        CSpace
            The free cells and their states. The load's centre ranges over x
            from 0 to the second wall plus one load length (as in the paper)
            and y over the arena's breadth.
        """
        step = board.d_cor / cells_per_dcor
        x_max = board.slit2 + board.wall + load.length
        xs = (np.arange(math.ceil(x_max / step)) + 0.5) * step
        ys = (np.arange(math.ceil(board.breadth / step)) + 0.5) * step
        thetas = np.arange(n_theta) * (2 * math.pi / n_theta)
        reach = max(math.hypot(px, py) for rect in load.body_parts()
                    for px, py in ((rect[0], rect[1]), (rect[2], rect[3]), (rect[0], rect[3]), (rect[2], rect[1])))
        margin = (step * math.sqrt(2) / 2 + reach * math.pi / n_theta) if cautious else 0.0
        pad = math.ceil((reach + margin) / step) + 1
        walls = _wall_picture(board, step, len(xs), len(ys), pad)
        free = np.zeros((n_theta, len(ys), len(xs)), dtype=bool)
        labels = np.full(free.shape, BLOCKED, dtype=np.int8)
        gx, gy = np.meshgrid(xs, ys)
        for k, theta in enumerate(thetas):
            kernel = _load_picture(load, step, theta, pad, margin)
            overlap = signal.fftconvolve(walls, kernel[::-1, ::-1], mode="same")
            free[k] = overlap[pad:pad + len(ys), pad:pad + len(xs)] < 0.5
            named = state_arrays(board, load, gx, gy, np.full(gx.shape, theta))
            labels[k] = np.where(free[k], named, BLOCKED)
        return cls(board, load, xs.astype(np.float64), ys.astype(np.float64), thetas.astype(np.float64),
                   free, labels)

    def cell_of(self, x: float, y: float, theta: float) -> tuple[int, int, int]:
        """
        Return the grid cell holding a pose.

        Parameters
        ----------
        x, y, theta : float
            The pose; theta may be any angle.

        Returns
        -------
        tuple[int, int, int]
            (k, j, i), indexes into theta, y and x.
        """
        step = self.xs[1] - self.xs[0]
        turn = 2 * math.pi / len(self.thetas)
        k = round((theta % (2 * math.pi)) / turn) % len(self.thetas)
        return k, min(int(y / step), len(self.ys) - 1), min(int(x / step), len(self.xs) - 1)

    def pieces(self) -> NDArray[np.int32]:
        """
        Return the connected pieces of free space, with theta wrapping round.

        Returns
        -------
        NDArray[np.int32]
            A label per cell, 0 for blocked; two free cells share a label when
            a path of face-touching free cells joins them.
        """
        if self._pieces is None:
            self._pieces = _wrapped_label(self.free)
        return self._pieces

    def state_pieces(self) -> dict[str, int]:
        """
        Return how many separate pieces each state's free cells form.

        Returns
        -------
        dict[str, int]
            For each state, the number of connected pieces of its own cells.
        """
        return {name: int(_wrapped_label(self.labels == index).max()) for index, name in enumerate(STATES)}

    def coverage(self) -> dict[str, int]:
        """
        Return how many free cells each state holds, and how many match no state.

        Returns
        -------
        dict[str, int]
            Counts per state name, plus ``"none"`` for free cells no
            condition of Table S3 covers.
        """
        counts = {name: int((self.labels == index).sum()) for index, name in enumerate(STATES)}
        counts["none"] = int((self.labels == UNNAMED).sum())
        return counts

    def state_graph(self) -> set[tuple[str, str]]:
        """
        Return which states touch through free space.

        Returns
        -------
        set[tuple[str, str]]
            Pairs (A, B) in :data:`STATES` order, plus ``"none"`` for unnamed
            free cells, where a free cell of A shares a face with a free cell
            of B. These are the paper's connected edges (solid lines in Fig. 1C).
        """
        names = {index: name for index, name in enumerate(STATES)}
        names[UNNAMED] = "none"
        order = {name: index for index, name in enumerate([*STATES, "none"])}
        edges: set[tuple[str, str]] = set()
        for axis in range(3):
            if axis == 0:
                a, b = self.labels, np.roll(self.labels, -1, axis=0)
            else:
                cut = [slice(None)] * 3
                cut[axis] = slice(0, -1)
                a = self.labels[tuple(cut)]
                cut[axis] = slice(1, None)
                b = self.labels[tuple(cut)]
            touching = (a != b) & (a != BLOCKED) & (b != BLOCKED)
            for pair in set(zip(a[touching].tolist(), b[touching].tolist(), strict=True)):
                first, second = sorted((names[pair[0]], names[pair[1]]), key=order.__getitem__)
                edges.add((first, second))
        return edges

    def piece_graph(self) -> tuple[dict[tuple[str, int], int], set[tuple[tuple[str, int], tuple[str, int]]]]:
        """
        Return the map of state pieces: each connected piece of each state, and which pieces touch.

        A state's cells can fall in several separate pieces (state c, for
        example, also holds poses that can only be reached by pulling the
        load back from the exit). The paper's graph (Fig. 1C) is about the
        pieces a solver actually meets, so connections are traced piece by
        piece.

        Returns
        -------
        tuple[dict, set]
            ``sizes`` maps (state, piece number) to its number of cells, with
            pieces numbered from 1 in order of size; ``edges`` holds pairs of
            pieces that share a face of free space.
        """
        piece_of = np.zeros(self.labels.shape, dtype=np.int32)
        sizes: dict[tuple[str, int], int] = {}
        keys: dict[int, tuple[str, int]] = {}
        next_id = 1
        for index, name in enumerate(STATES):
            local = _wrapped_label(self.labels == index)
            counts = np.bincount(local.ravel())[1:]
            for rank, local_id in enumerate(np.argsort(-counts), start=1):
                piece_of[local == local_id + 1] = next_id
                keys[next_id] = (name, rank)
                sizes[(name, rank)] = int(counts[local_id])
                next_id += 1
        edges: set[tuple[tuple[str, int], tuple[str, int]]] = set()
        for axis in range(3):
            if axis == 0:
                a, b = piece_of, np.roll(piece_of, -1, axis=0)
            else:
                cut = [slice(None)] * 3
                cut[axis] = slice(0, -1)
                a = piece_of[tuple(cut)]
                cut[axis] = slice(1, None)
                b = piece_of[tuple(cut)]
            touching = (a != b) & (a > 0) & (b > 0)
            for first, second in set(zip(a[touching].tolist(), b[touching].tolist(), strict=True)):
                edges.add(tuple(sorted((keys[first], keys[second]))))  # type: ignore[arg-type]
        return sizes, edges

    def route(self, start: tuple[float, float, float], goal: str,
              avoid: tuple[str, ...] = ()) -> list[tuple[float, float, float]]:
        """
        Return the shortest route of free cells from a pose to the nearest cell of a goal state.

        Parameters
        ----------
        start : tuple[float, float, float]
            The starting pose.
        goal : str
            The state to reach.
        avoid : tuple[str, ...]
            States the route may not enter.

        Returns
        -------
        list[tuple[float, float, float]]
            Poses at the centres of the cells along the route, or an empty
            list when no route exists. Steps between face-touching cells cost
            their length, with turning weighted by the paper's rav.
        """
        step = float(self.xs[1] - self.xs[0])
        turn = float(self.thetas[1] - self.thetas[0]) * self.load.r_av_paper()
        allowed = self.free.copy()
        for name in avoid:
            allowed &= self.labels != STATES.index(name)
        origin = self.cell_of(*start)
        if not allowed[origin]:
            return []
        number = np.full(allowed.shape, -1, dtype=np.int64)
        cells = np.argwhere(allowed)
        number[allowed] = np.arange(len(cells))
        rows, cols, weights = [], [], []
        for axis, price in ((0, turn), (1, step), (2, step)):
            if axis == 0:
                a, b = number, np.roll(number, -1, axis=0)
            else:
                cut = [slice(None)] * 3
                cut[axis] = slice(0, -1)
                a = number[tuple(cut)]
                cut[axis] = slice(1, None)
                b = number[tuple(cut)]
            both = (a >= 0) & (b >= 0)
            rows.append(a[both])
            cols.append(b[both])
            weights.append(np.full(int(both.sum()), price))
        graph = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(len(cells), len(cells))).tocsr()
        source = int(number[origin])
        distance, previous = csgraph.dijkstra(graph, directed=False, indices=source, return_predecessors=True)
        targets = np.flatnonzero((self.labels[allowed] == STATES.index(goal)) & np.isfinite(distance))
        if len(targets) == 0:
            return []
        node = int(targets[np.argmin(distance[targets])])
        path = [node]
        while path[-1] != source:
            path.append(int(previous[path[-1]]))
        return [(float(self.xs[i]), float(self.ys[j]), float(self.thetas[k]))
                for k, j, i in (cells[n] for n in path[::-1])]


def _wall_picture(board: Board, step: float, nx: int, ny: int, pad: int) -> NDArray[np.float64]:
    """Draw the walls and everything outside the arena as 1s on a padded grid of square cells."""
    cx = (np.arange(nx + 2 * pad) - pad + 0.5) * step
    cy = (np.arange(ny + 2 * pad) - pad + 0.5) * step
    gx, gy = np.meshgrid(cx, cy)
    half = step / 2
    out = (gx < 0) | (gy < 0) | (gy > board.breadth)
    for x0, y0, x1, y1 in board.walls(0.0):
        out |= (gx + half > x0) & (gx - half < x1) & (gy + half > y0) & (gy - half < y1)
    picture: NDArray[np.float64] = out.astype(np.float64)
    return picture


def _load_picture(load: Load, step: float, theta: float, pad: int, margin: float = 0.0) -> NDArray[np.float64]:
    """Draw the load at one angle, each part grown by ``margin``, as 1s on a grid centred on its centre of mass."""
    offsets = np.arange(-pad, pad + 1) * step
    gx, gy = np.meshgrid(offsets, offsets)
    bx = gx * math.cos(theta) + gy * math.sin(theta)
    by = -gx * math.sin(theta) + gy * math.cos(theta)
    inside = np.zeros(gx.shape, dtype=bool)
    for x0, y0, x1, y1 in load.body_parts():
        inside |= (bx >= x0 - margin) & (bx <= x1 + margin) & (by >= y0 - margin) & (by <= y1 + margin)
    picture: NDArray[np.float64] = inside.astype(np.float64)
    return picture


def _wrapped_label(mask: NDArray[np.bool_]) -> NDArray[np.int32]:
    """Label face-connected pieces of a mask whose first axis (theta) wraps round."""
    labelled, count = ndimage.label(mask)
    labelled = labelled.astype(np.int32)
    parent = list(range(count + 1))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seam = mask[0] & mask[-1]
    for a, b in set(zip(labelled[0][seam].tolist(), labelled[-1][seam].tolist(), strict=True)):
        parent[root(a)] = root(b)
    roots = np.array([root(i) for i in range(count + 1)], dtype=np.int32)
    _, dense = np.unique(roots, return_inverse=True)
    result: NDArray[np.int32] = dense.astype(np.int32)[labelled]
    return result
