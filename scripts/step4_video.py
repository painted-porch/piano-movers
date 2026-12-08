"""
Make a video of one step 4 attempt: the puzzle board, the load and its ants, with ants drawn as ants.

The attempt is re-simulated from its seed with every ant's role recorded, after
checking that the re-run matches the stored step 4 record. Left: the whole
board. Right: a window that follows the load, magnified, so the 3 mm ants can
be seen on the large board.

Usage
-----
    .venv/bin/python scripts/step4_video.py STEP4_DIR --condition "large, with skirt" --seed 7 [--speed 20]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from step4_puzzle import CONDITIONS, KEEP_EVERY

from piano_movers.ants import INFORMED, LIFTER, PULLER, Colony, _rotate
from piano_movers.drawing import ant_shapes
from piano_movers.geometry import polygon
from piano_movers.states import STATES, state_arrays

COLOURS = {INFORMED: "#e67e22", PULLER: "#2c6fbb", LIFTER: "#9a9a9a"}
ANT_LENGTH = 0.3


def replay(condition: str, seed: int, stored: np.ndarray) -> tuple[Colony, int]:
    """Re-run one attempt with sites recorded until it is solved, and check it against the stored record."""
    board, load, params, _ = CONDITIONS[condition]
    colony = Colony(load, params, seed=seed, board=board, start=(board.slit1 / 2, board.breadth / 2, 0.0),
                    keep_sites=True)
    h = STATES.index("h")
    end = float(stored[-1, 0]) + 1.0
    solved_at, seen = None, 0
    while colony.t < end and solved_at is None:
        colony.next_event()
        rows = colony.trace.rows
        while seen < len(rows) and solved_at is None:
            r = rows[seen]
            if int(state_arrays(board, load, np.array(r[1]), np.array(r[2]), np.array(r[3]))) == h:
                solved_at = seen
            seen += 1
    kept = colony.trace.array()[::KEEP_EVERY]
    n = min(len(kept), len(stored))
    if not np.allclose(kept[:n], stored[:n], equal_nan=True):
        raise SystemExit(f"re-run of {condition} seed {seed} does not match the stored step 4 record")
    return colony, (solved_at if solved_at is not None else len(colony.sites) - 1)


def draw(ax: Axes, colony: Colony, k: int, window: tuple[float, float, float, float] | None) -> None:
    """Draw the board's walls, the load and its ants at sample k, in a window or over the whole board."""
    board, load = colony.board, colony.load
    assert board is not None
    end = board.slit2 + board.wall + 1.3 * load.length
    ax.set_facecolor("#f7f3ea")
    ax.plot([end, 0, 0, end], [0, 0, board.breadth, board.breadth], color="#333", lw=1.5)
    for x0, y0, x1, y1 in board.walls(0.0):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#333"))
    rows = colony.trace.rows
    x, y, theta = rows[k][1], rows[k][2], rows[k][3]
    trail = np.array([r[1:3] for r in rows[max(0, k - 3000):k + 1]])
    ax.plot(trail[:, 0], trail[:, 1], color="#c9a227", lw=1.0, zorder=1)
    for rect in load.body_parts():
        ax.add_patch(Polygon(polygon(rect, x, y, theta), color="#6b4f3a", zorder=2))
    role, phi = colony.sites[k]
    here = np.array([x, y]) + _rotate(colony.site_pos, theta)
    pulls = _rotate(colony.site_normal, phi + theta)
    normals = _rotate(colony.site_normal, theta)
    for kind, colour in COLOURS.items():
        idx = np.flatnonzero(role == kind)
        if len(idx):
            way = normals[idx] if kind == LIFTER else pulls[idx]
            bodies, lines = ant_shapes(here[idx], way, ANT_LENGTH)
            ax.add_collection(LineCollection(lines, colors="#2b2b2b", linewidths=0.6, zorder=3))
            ax.add_collection(PolyCollection(bodies, facecolors=colour, edgecolors="#2b2b2b", linewidths=0.3, zorder=4))
    if window is None:
        ax.set_xlim(-0.02 * end, end)
        ax.set_ylim(-0.03 * board.breadth, 1.03 * board.breadth)
    else:
        ax.set_xlim(window[0], window[1])
        ax.set_ylim(window[2], window[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> int:
    """Render one attempt and write its video into the step 4 folder."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--speed", type=float, default=20.0)
    parser.add_argument("--dpi", type=int, default=90)
    args = parser.parse_args()
    attempts = np.load(args.out / "attempts.npz")
    stored = attempts[f"{args.condition}|{args.seed}|samples"]
    colony, last = replay(args.condition, args.seed, stored)
    board, load, _, _ = CONDITIONS[args.condition]
    states = state_arrays(board, load, *colony.trace.array()[:, 1:4].T)
    fps = 20
    every = max(1, round(args.speed / (fps * colony.record_every)))
    frames = args.out / "video-frames"
    frames.mkdir(exist_ok=True)
    half = 0.75 * load.length
    ks = list(range(0, last + 1, every)) + [last] * fps * 2
    for n, k in enumerate(ks):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={"width_ratios": [1.45, 1]})
        fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.1, wspace=0.04)
        draw(axes[0], colony, k, None)
        x, y = colony.trace.rows[k][1], colony.trace.rows[k][2]
        draw(axes[1], colony, k, (x - half, x + half, y - half, y + half))
        role = colony.sites[k][0]
        name = STATES[states[k]] if states[k] >= 0 else "none"
        solved = " - SOLVED" if k == last and name == "h" else ""
        axes[0].set_title(f"The whole board ({board.unit}); state {name}{solved}", fontsize=10)
        axes[1].set_title(f"Following the load, magnified: {int((role > 0).sum())} ants holding, "
                          f"{int(((role == INFORMED) | (role == PULLER)).sum())} pulling", fontsize=10)
        t = colony.trace.rows[k][0]
        fig.suptitle(f"Simulated ants in the puzzle: {args.condition} load, seed {args.seed}   "
                     f"{int(t // 60)} min {t % 60:04.1f} s   (shown {args.speed:g}x faster than real time)",
                     fontsize=11)
        handles = [Line2D([], [], color=COLOURS[INFORMED], lw=3, label="knows the way"),
                   Line2D([], [], color=COLOURS[PULLER], lw=3, label="pulls along the motion it feels"),
                   Line2D([], [], color=COLOURS[LIFTER], lw=3, label="holds on, not pulling"),
                   Line2D([], [], color="#c9a227", lw=2, label="path of the load")]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
        fig.savefig(frames / f"{n:05d}.png", dpi=args.dpi)
        plt.close(fig)
    tag = args.condition.replace(", ", "-").replace(" ", "-")
    video = args.out / f"puzzle-{tag}-seed{args.seed}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(frames / "%05d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(video)], check=True)
    for frame in frames.iterdir():
        frame.unlink()
    frames.rmdir()
    print(video, f"{len(ks) / fps:.0f} s of video, last sample at {colony.trace.rows[last][0]:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
