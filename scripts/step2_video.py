"""
Make step 2's video: a small and a large colony carrying their loads in open space, side by side.

Each run is re-simulated from its seed with every ant's role recorded, after
checking that the re-run matches the stored step 2 trace exactly. Each ant is
drawn 3 mm long (the real ants' size) at its place on the load, pointing the
way it pulls: orange if it still knows the way, blue if it pulls along the
motion it feels, grey if it only holds on. The camera follows each load; the
faint grid is fixed to the ground, so its drift shows the load's motion.

Usage
-----
    .venv/bin/python scripts/step2_video.py STEP2_DIR [--seed 1] [--seconds 400] [--speed 10]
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
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from piano_movers.ants import INFORMED, LARGE, LIFTER, PULLER, SMALL, Colony, Params, _rotate
from piano_movers.geometry import ANT_SIM_LARGE_LOAD, ANT_SIM_SMALL_LOAD, Load, polygon

ANT_LENGTH = 0.3
COLOURS = {INFORMED: "#e67e22", PULLER: "#2c6fbb", LIFTER: "#9a9a9a"}


def simulate(load: Load, params: Params, seed: int, seconds: float, stored: np.ndarray) -> Colony:
    """Re-run one colony with its sites recorded, and check it matches the stored trace."""
    colony = Colony(load, params, seed=seed, keep_sites=True)
    again = colony.run(seconds).array()
    n = min(len(again), len(stored))
    if not np.array_equal(again[:n], stored[:n], equal_nan=True):
        raise SystemExit(f"re-run of seed {seed} does not match the stored step 2 trace")
    return colony


def draw_panel(ax: Axes, colony: Colony, k: int, title: str, grid: float) -> None:
    """Draw one colony at sample k: ground grid, trail, load and ants."""
    rows = colony.trace.array()
    x, y, theta = rows[k, 1], rows[k, 2], rows[k, 3]
    half = 0.9 * colony.load.length
    ax.set_xlim(x - half, x + half)
    ax.set_ylim(y - half, y + half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for g in np.arange(np.floor((x - half) / grid) * grid, x + half + grid, grid):
        ax.axvline(g, color="#dcdcdc", lw=0.8, zorder=0)
    for g in np.arange(np.floor((y - half) / grid) * grid, y + half + grid, grid):
        ax.axhline(g, color="#dcdcdc", lw=0.8, zorder=0)
    start = max(0, k - 600)
    ax.plot(rows[start:k + 1, 1], rows[start:k + 1, 2], color="#c9a227", lw=1.2, zorder=1)
    for rect in colony.load.body_parts():
        ax.add_patch(Polygon(polygon(rect, x, y, theta), color="#6b4f3a", zorder=2))
    role, phi = colony.sites[k]
    here = np.array([x, y]) + _rotate(colony.site_pos, theta)
    pulls = _rotate(colony.site_normal, phi + theta)
    normals = _rotate(colony.site_normal, theta)
    for kind, colour in COLOURS.items():
        idx = np.flatnonzero(role == kind)
        if len(idx) == 0:
            continue
        way = normals[idx] if kind == LIFTER else pulls[idx]
        ends = here[idx] + ANT_LENGTH * way
        for a, b in zip(here[idx], ends, strict=True):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=2.2, solid_capstyle="round", zorder=3)
    holding = int((role > 0).sum())
    pulling = int(((role == INFORMED) | (role == PULLER)).sum())
    ax.set_title(f"{title}\n{holding} ants holding, {pulling} pulling", fontsize=10)


def main() -> int:
    """Render both colonies and write open-space.mp4 into the step 2 folder."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=400.0)
    parser.add_argument("--speed", type=float, default=10.0)
    args = parser.parse_args()
    traces = np.load(args.out / "traces.npz")
    small = simulate(ANT_SIM_SMALL_LOAD, SMALL, args.seed, args.seconds, traces[f"small_{args.seed}"])
    large = simulate(ANT_SIM_LARGE_LOAD, LARGE, args.seed, args.seconds, traces[f"large_{args.seed}"])
    frames = args.out / "video-frames"
    frames.mkdir(exist_ok=True)
    fps = 20
    every = max(1, round(args.speed / (fps * small.record_every)))
    count = min(len(small.sites), len(large.sites))
    for n, k in enumerate(range(0, count, every)):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.6))
        fig.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.1, wspace=0.08)
        draw_panel(axes[0], small, k, "Small load, 15 places to hold (grid squares: 0.25 cm)", 0.25)
        draw_panel(axes[1], large, k, "Large load, 120 places to hold (grid squares: 2 cm)", 2.0)
        fig.suptitle(f"Simulated ants in open space, {small.trace.rows[k][0]:5.1f} s   "
                     f"(shown {args.speed:g}x faster than real time; the way home is to the right)", fontsize=11)
        handles = [Line2D([], [], color=COLOURS[INFORMED], lw=3, label="knows the way"),
                   Line2D([], [], color=COLOURS[PULLER], lw=3, label="pulls along the motion it feels"),
                   Line2D([], [], color=COLOURS[LIFTER], lw=3, label="holds on, not pulling"),
                   Line2D([], [], color="#c9a227", lw=2, label="path of the load")]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
        fig.savefig(frames / f"{n:05d}.png", dpi=90)
        plt.close(fig)
    video = args.out / "open-space.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(frames / "%05d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(video)], check=True)
    for frame in frames.iterdir():
        frame.unlink()
    frames.rmdir()
    print(video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
