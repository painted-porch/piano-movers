"""
Make the video of a step 7 colony run from its turn-by-turn record (no re-simulation).

Each turn's record holds the load's pose and every place's role and pulling
angle, so the video draws exactly what happened. Left: the whole board. Right:
a window that follows the load, magnified. Each ant is drawn 3 mm long at its
place, pointing the way it pulls: orange while it still knows the way, blue
when it pulls, grey when it holds on without pulling. Below: the run's
spending, for model runs.

Usage
-----
    .venv/bin/python scripts/step7_video.py RUN_DIR [--fps 10]
"""

from __future__ import annotations

import argparse
import json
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
from step4_puzzle import CONDITIONS

from piano_movers.ants import EMPTY, LIFTER, PULLER, _rotate, sites_on_outline
from piano_movers.drawing import ant_shapes
from piano_movers.geometry import Board, Load, polygon

INFORMED_SECONDS = 1 / 0.09
COLOURS = {"informed": "#e67e22", "pulling": "#2c6fbb", "holding": "#9a9a9a"}


def draw(ax: Axes, board: Board, load: Load, turns: list[dict[str, object]], k: int,
         joined: dict[int, float], window: tuple[float, float, float, float] | None) -> None:
    """Draw the walls, the load's path so far, the load and its ants at turn k."""
    row = turns[k]
    x, y, theta = float(row["x"]), float(row["y"]), float(row["theta"])  # type: ignore[arg-type]
    end = board.slit2 + board.wall + 1.3 * load.length
    ax.set_facecolor("#f7f3ea")
    ax.plot([end, 0, 0, end], [0, 0, board.breadth, board.breadth], color="#333", lw=1.5)
    for x0, y0, x1, y1 in board.walls(0.0):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#333"))
    trail = np.array([[float(t["x"]), float(t["y"])] for t in turns[:k + 1]])  # type: ignore[arg-type]
    ax.plot(trail[:, 0], trail[:, 1], color="#c9a227", lw=1.0, zorder=1)
    for rect in load.body_parts():
        ax.add_patch(Polygon(polygon(rect, x, y, theta), color="#6b4f3a", zorder=2))
    roles = np.array(row["roles"])
    phi = np.array(row["phi"], dtype=float)
    pos, normal = sites_on_outline(load, len(roles))
    here = np.array([x, y]) + _rotate(pos, theta)
    pulls, faces = _rotate(normal, phi + theta), _rotate(normal, theta)
    t = float(row["t"])  # type: ignore[arg-type]
    kinds = {"informed": [], "pulling": [], "holding": []}  # type: dict[str, list[int]]
    for i, role in enumerate(roles):
        if role == EMPTY:
            continue
        knows = t - joined.get(i, t) < INFORMED_SECONDS
        kinds["holding" if role == LIFTER else ("informed" if knows else "pulling")].append(i)
    for kind, idx in kinds.items():
        if idx:
            way = faces[idx] if kind == "holding" else pulls[idx]
            bodies, lines = ant_shapes(here[idx], way, 0.3)
            ax.add_collection(LineCollection(lines, colors="#2b2b2b", linewidths=0.6, zorder=3))
            ax.add_collection(PolyCollection(bodies, facecolors=COLOURS[kind], edgecolors="#2b2b2b", linewidths=0.3,
                                             zorder=4))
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
    """Render the run's video into its folder."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    turns = [json.loads(line) for line in (args.run / "turns.jsonl").read_text().splitlines()]
    board, load, _, _ = CONDITIONS[config["condition"]]
    brain = "AI ants (" + str(config["model"]) + ")" if config["brain"] == "model" else "rule-following ants"
    frames = args.run / "video-frames"
    frames.mkdir(exist_ok=True)
    joined: dict[int, float] = {}
    previous = [EMPTY] * len(turns[0]["roles"])
    half = 0.75 * load.length
    for n, row in enumerate(turns + [turns[-1]] * args.fps * 2):
        k = min(n, len(turns) - 1)
        for i, role in enumerate(row["roles"]):
            if role != EMPTY and previous[i] == EMPTY:
                joined[i] = float(row["t"])
        previous = list(row["roles"])
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.45, 1]})
        fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.12, wspace=0.04)
        draw(axes[0], board, load, turns, k, joined, None)
        x, y = float(row["x"]), float(row["y"])
        draw(axes[1], board, load, turns, k, joined, (x - half, x + half, y - half, y + half))
        roles = np.array(row["roles"])
        pulling = int(((roles == PULLER) | (roles == 1)).sum())
        axes[0].set_title(f"The whole board; state {row['state']}" + ("  -  OUT!" if row["state"] == "h" else ""),
                          fontsize=10)
        axes[1].set_title(f"Following the load, magnified: {int((roles != EMPTY).sum())} holding, {pulling} pulling",
                          fontsize=10)
        spent = f"   spent ${float(row['spent']):.2f}" if config["brain"] == "model" else ""
        group = str(config["condition"]).replace(", with skirt", " group, skirted load").replace(", no skirt", " group")
        sees = {"grip": "each feels only its own grip", "load": "each sees the whole load",
                "board": "each sees the whole board"}[str(config.get("vision", "grip"))]
        fig.suptitle(f"{brain} carrying the load ({sees}): {group}, seed {config['seed']}   "
                     f"{int(row['t'] // 60)} min {row['t'] % 60:04.1f} s{spent}   (one frame a second, "
                     f"{args.fps}x real time)", fontsize=11)
        handles = [Line2D([], [], color=COLOURS["informed"], lw=3, label="just arrived, knows the way"),
                   Line2D([], [], color=COLOURS["pulling"], lw=3, label="pulling"),
                   Line2D([], [], color=COLOURS["holding"], lw=3, label="holding on, not pulling"),
                   Line2D([], [], color="#c9a227", lw=2, label="path of the load")]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
        fig.savefig(frames / f"{n:05d}.png", dpi=90)
        plt.close(fig)
    video = args.run / "colony.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", str(frames / "%05d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(video)], check=True)
    for frame in frames.iterdir():
        frame.unlink()
    frames.rmdir()
    print(video, f"{len(turns) / args.fps:.0f} s of video")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
