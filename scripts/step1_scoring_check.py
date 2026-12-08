"""
Step 1: check that the puzzle and its scoring match the paper, before any ant is simulated.

For the large and small simulated ant boards (Supplementary Table S2) this
builds the configuration space at the paper's grid size and checks:

Everything uses the cautious grid (a free cell is a free pose); the plain
grid, judged at cell centres, is built too and its extra connections are
reported, because on the small board it lets the load pass through walls
only two or three cells thick.

1. The map of states (which states connect through free space) against the
   paper's Fig. 1C, piece by piece.
2. Coverage: how many free poses Table S3's conditions leave unnamed.
3. The grid against exact geometry, on random poses.
4. The best route out: its order of states, and its length in units of the
   second chamber's width, after straightening it with exact collision checks
   (the paper draws its minimum at about 8 units in Fig. 2A).
5. The dead end b: no way out of it except back through a.

Usage
-----
    .venv/bin/python scripts/step1_scoring_check.py OUT_DIR
"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon, Rectangle

from piano_movers.cspace import CSpace
from piano_movers.geometry import (
    ANT_SIM_LARGE,
    ANT_SIM_LARGE_LOAD,
    ANT_SIM_SMALL,
    ANT_SIM_SMALL_LOAD,
    Board,
    Load,
    polygon,
)
from piano_movers.states import STATES, collides, path_length, state

#: Fig. 1C: solid lines (connected) and dashed lines (next to each other, not connected).
PAPER_CONNECTED = {("a", "b"), ("a", "c"), ("c", "e"), ("c", "e'"), ("e", "f"), ("e'", "f"), ("f", "h"),
                   ("g", "h")}
PAPER_BLOCKED = {("b", "e"), ("b", "e'"), ("b", "f"), ("c", "g"), ("e", "g"), ("e'", "g")}
#: Grid sizes of Supplementary Table S2 (x, y, theta) are matched by these settings.
GRIDS = {"ant large (sim)": (62, 464), "ant small (sim)": (62, 469)}
COLOURS = {"a": "#e8706a", "b": "#a64ac9", "c": "#8f8f8f", "e": "#e6c619", "e'": "#b8a10f",
           "f": "#3fb94a", "g": "#f08a24", "h": "#2f6fd6"}


def main_graph(space: CSpace) -> tuple[set[tuple[str, str]], list[dict[str, object]]]:
    """
    Trace the state map from the start piece, and list the pockets off it.

    Parameters
    ----------
    space : CSpace
        The built configuration space.

    Returns
    -------
    tuple[set, list]
        The connections between each state's main piece (its largest), and
        every other piece of 100 cells or more with what it touches.
    """
    sizes, edges = space.piece_graph()
    main = {(a[0], b[0]) for a, b in edges if a[1] == 1 and b[1] == 1}
    pockets = []
    for piece, size in sorted(sizes.items()):
        if piece[1] > 1 and size >= 100:
            touches = sorted({f"{o[0]}{'' if o[1] == 1 else ' pocket'}" for e in edges
                              for p, o in (e, e[::-1]) if p == piece})
            pockets.append({"state": piece[0], "cells": size, "touches": touches})
    return main, pockets


def straighten(board: Board, load: Load, route: list[tuple[float, float, float]],
               samples_per_unit: int = 400) -> list[tuple[float, float, float]]:
    """
    Shorten a grid route by replacing runs of it with straight moves that touch no wall.

    Parameters
    ----------
    board, load : Board, Load
        The puzzle.
    route : list[tuple[float, float, float]]
        Poses from :meth:`CSpace.route`.
    samples_per_unit : int
        Exact collision checks per unit of path length along each straight move.

    Returns
    -------
    list[tuple[float, float, float]]
        A route through some of the same poses, each step a straight move in
        (x, y, unwrapped theta) checked against the exact geometry.
    """
    poses = np.array(route)
    poses[:, 2] = np.unwrap(poses[:, 2])
    r_av, d = load.r_av_paper(), board.d_cor

    def clear(a: np.ndarray, b: np.ndarray) -> bool:
        span = path_length(np.vstack([a, b]), r_av, d)
        n = max(2, int(span * samples_per_unit))
        return not any(collides(board, load, *(a + (b - a) * t)) for t in np.linspace(0, 1, n))

    out, i = [poses[0]], 0
    while i < len(poses) - 1:
        low, high = i + 1, len(poses) - 1
        best = i + 1
        while low <= high:
            mid = (low + high) // 2
            if clear(poses[i], poses[mid]):
                best, low = mid, mid + 1
            else:
                high = mid - 1
        out.append(poses[best])
        i = best
    return [tuple(map(float, p)) for p in out]  # type: ignore[misc]


def check_board(board: Board, load: Load, out: Path, rng: np.random.Generator) -> dict[str, object]:
    """Run every step 1 check on one board and draw its pictures."""
    per_dcor, n_theta = GRIDS[board.name]
    begun = time.time()
    space = CSpace.build(board, load, cells_per_dcor=per_dcor, n_theta=n_theta, cautious=True)
    built = time.time() - begun
    main, pockets = main_graph(space)
    plain = CSpace.build(board, load, cells_per_dcor=per_dcor, n_theta=n_theta)
    plain_main, _ = main_graph(plain)
    coverage = space.coverage()

    xs = rng.uniform(0, space.xs[-1], 5000)
    ys = rng.uniform(0, board.breadth, 5000)
    ts = rng.uniform(0, 2 * math.pi, 5000)
    grid = np.array([space.free[space.cell_of(x, y, t)] for x, y, t in zip(xs, ys, ts, strict=True)])
    exact = np.array([not collides(board, load, x, y, t) for x, y, t in zip(xs, ys, ts, strict=True)])

    start = (board.slit1 / 2, board.breadth / 2, 0.0)
    route = space.route(start, "h")
    on_grid = [state(board, load, *p) for p in route]
    order = [s for i, s in enumerate(on_grid) if i == 0 or s != on_grid[i - 1]]
    straight = straighten(board, load, route)
    dense = np.vstack([np.linspace(a, b, 30) for a, b in itertools.pairwise(straight)])
    dense_states = [state(board, load, *p) for p in dense]
    straight_order = [s for i, s in enumerate(dense_states) if i == 0 or s != dense_states[i - 1]]

    b_pose = (board.slit1 + 0.1 * board.d_cor - (load.length / 2 - load.centroid_offset()), board.breadth / 2, 0.0)
    escape = space.route(b_pose, "h", avoid=("a",))

    result = {
        "board": board.name, "unit": board.unit, "d_cor": board.d_cor,
        "grid": list(space.free.shape[::-1]), "build_seconds": round(built, 1),
        "free_cells": int(space.free.sum()), "cells_per_state": coverage,
        "unnamed_share": coverage["none"] / int(space.free.sum()),
        "main_connections": sorted(main),
        "plain_grid_extra_connections": sorted(plain_main - PAPER_CONNECTED),
        "paper_connections_found": sorted(PAPER_CONNECTED & main),
        "paper_connections_missing": sorted(PAPER_CONNECTED - main),
        "paper_blocked_but_connected": sorted(PAPER_BLOCKED & main),
        "extra_connections": sorted(main - PAPER_CONNECTED),
        "pockets": pockets,
        "grid_vs_exact_agreement": float((grid == exact).mean()),
        "grid_is_cautious": True,
        "grid_free_exact_blocked": int((grid & ~exact).sum()),
        "grid_blocked_exact_free": int((~grid & exact).sum()),
        "route_states_grid": order,
        "route_states_straightened": straight_order,
        "route_length_grid_dcor": path_length(np.array(route), load.r_av_paper(), board.d_cor),
        "route_length_straightened_dcor": path_length(np.array(straight), load.r_av_paper(), board.d_cor),
        "route_poses_colliding_exactly": int(sum(collides(board, load, *p) for p in dense)),
        "escape_from_b_without_a": "none found" if not escape else f"{len(escape)} cells",
        "centroid_offset_over_length": load.centroid_offset() / load.length,
    }
    tag = board.name.split(" (")[0].replace(" ", "-")
    draw_state_map(space, out / f"{tag}-state-map.png")
    draw_route(board, load, dense, dense_states, out / f"{tag}-best-route.png")
    film_route(board, load, dense, dense_states, out / f"{tag}-best-route.mp4")
    return result


def draw_state_map(space: CSpace, path: Path) -> None:
    """Draw the free poses seen from above the y axis: position along the board against angle, coloured by state."""
    names = list(STATES)
    picture = np.full((len(space.thetas), len(space.xs)), -1)
    for index in range(len(names)):
        seen = (space.labels == index).any(axis=1)
        picture = np.where(seen & (picture < 0), index, picture)
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = ListedColormap(["#ffffff"] + [COLOURS[n] for n in names])
    ax.imshow(picture + 1, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=len(names),
              extent=(space.xs[0], space.xs[-1], 0, 360), interpolation="nearest")
    for x in (space.board.slit1, space.board.slit2):
        ax.axvline(x, color="k", lw=0.8, ls=":")
    ax.set_xlabel(f"position of the load's centre along the board ({space.board.unit})")
    ax.set_ylabel("angle of the load (degrees; 0 = short crossbar toward the exit)")
    ax.set_title(f"{space.board.name}: every pose the load can take, by state\n(dotted lines: the two slit walls)",
                 fontsize=10)
    for name in names:
        ax.plot([], [], "s", color=COLOURS[name], label=name)
    ax.legend(loc="upper left", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _board_axes(ax: Axes, board: Board, load: Load) -> None:
    """Draw the arena walls on an axis."""
    end = board.slit2 + board.wall + load.length * 1.1
    ax.plot([end, 0, 0, end], [0, 0, board.breadth, board.breadth], color="#333", lw=1.2)
    for x0, y0, x1, y1 in board.walls(0):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#333"))
    ax.set_xlim(-0.02 * end, end)
    ax.set_ylim(-0.03 * board.breadth, board.breadth * 1.03)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_route(board: Board, load: Load, poses: np.ndarray, names: list[str | None], path: Path) -> None:
    """Draw the best route as faint snapshots of the load, coloured by the state it is in."""
    fig, ax = plt.subplots(figsize=(9, 6))
    _board_axes(ax, board, load)
    for pose, name in list(zip(poses, names, strict=True))[:: max(1, len(poses) // 28)]:
        for rect in load.body_parts():
            ax.add_patch(Polygon(polygon(rect, *pose), color=COLOURS.get(name or "", "#000"), alpha=0.35, lw=0))
    seen = []
    for name in names:
        if name not in seen:
            seen.append(name)
    for name in seen:
        ax.plot([], [], "s", color=COLOURS.get(name or "", "#000"), label=name)
    ax.legend(loc="upper left", fontsize=8, title="state")
    ax.set_title(f"{board.name}: the shortest way out, in order {' > '.join(str(n) for n in seen)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def film_route(board: Board, load: Load, poses: np.ndarray, names: list[str | None], path: Path) -> None:
    """Write the best route as a short movie, one frame per pose."""
    frames = path.with_suffix("")
    frames.mkdir(exist_ok=True)
    for n, (pose, name) in enumerate(zip(poses[::2], names[::2], strict=True)):
        fig, ax = plt.subplots(figsize=(8, 5))
        _board_axes(ax, board, load)
        for rect in load.body_parts():
            ax.add_patch(Polygon(polygon(rect, *pose), color=COLOURS.get(name or "", "#000")))
        ax.set_title(f"{board.name}   state {name}", fontsize=11)
        fig.savefig(frames / f"{n:04d}.png", dpi=90)
        plt.close(fig)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i", str(frames / "%04d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(path)], check=True)
    for frame in frames.iterdir():
        frame.unlink()
    frames.rmdir()


def main() -> int:
    """Run step 1 on both simulated boards and write results.json beside the pictures."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261208)
    results = [check_board(ANT_SIM_LARGE, ANT_SIM_LARGE_LOAD, out, rng),
               check_board(ANT_SIM_SMALL, ANT_SIM_SMALL_LOAD, out, rng)]
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
