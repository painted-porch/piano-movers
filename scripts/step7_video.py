"""
Make the video of a step 7 colony run from its turn-by-turn record (no re-simulation).

Each turn's record holds the load's pose and every place's role and pulling
angle, so the video draws exactly what happened. Left: the whole board. Right:
a window that follows the load, magnified. Each ant is drawn 3 mm long at its
place, pointing the way it pulls: orange while it still knows the way, blue
when it pulls, grey when it holds on without pulling. Below: the run's
spending, for model runs.

Extra ants that are not AI (in mixed colonies) are drawn purple.

Usage
-----
    .venv/bin/python scripts/step7_video.py RUN_DIR [--fps 10] [--out VIDEO.mp4]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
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
from piano_movers.live import brain as brain_label
from piano_movers.live import sight
from piano_movers.states import fully_out

INFORMED_SECONDS = 1 / 0.09
#: Opacity of a departing ant over the frames after it leaves, and of a new ant over its first frames.
FADE_OUT = (0.9, 0.6, 0.3)
FADE_IN = (0.35, 0.7)
#: For runs that did not record their events: a departure counts as knocked off when its place came this close
#: to a wall (cm) anywhere along the load's move that turn (the model knocks an ant off within 0.05 cm). A run
#: whose ants never chose to let go counts every departure as knocked off.
KNOCK_DISTANCE = 0.06


def swept_near_wall(board: Board, site: np.ndarray, before: dict[str, object], after: dict[str, object]) -> bool:
    """Return whether a place on the load came near a wall anywhere along the load's move during a turn."""
    for f in np.linspace(0.0, 1.0, 11):
        x = (1 - f) * float(before["x"]) + f * float(after["x"])  # type: ignore[arg-type]
        y = (1 - f) * float(before["y"]) + f * float(after["y"])  # type: ignore[arg-type]
        theta = (1 - f) * float(before["theta"]) + f * float(after["theta"])  # type: ignore[arg-type]
        if near_wall(board, np.array([x, y]) + _rotate(site[None, :], theta)[0]):
            return True
    return False


def near_wall(board: Board, point: np.ndarray) -> bool:
    """Return whether a point is within KNOCK_DISTANCE of a slit wall or the arena's edge."""
    px, py = float(point[0]), float(point[1])
    if py < KNOCK_DISTANCE or py > board.breadth - KNOCK_DISTANCE or px < KNOCK_DISTANCE:
        return True
    for x0, y0, x1, y1 in board.walls(0.0):
        dx, dy = max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1)
        if (dx * dx + dy * dy) ** 0.5 < KNOCK_DISTANCE:
            return True
    return False
COLOURS = {"informed": "#e67e22", "pulling": "#2c6fbb", "holding": "#9a9a9a", "rule": "#8e44ad"}
SEES = {"grip": "each feels only its own grip", "load": "each sees the whole load",
        "board": "each sees the whole board", "none": "they read no view"}


def draw(ax: Axes, board: Board, load: Load, turns: list[dict[str, object]], k: int,
         joined: dict[int, float], window: tuple[float, float, float, float] | None,
         ghosts: list[tuple[np.ndarray, np.ndarray, str, int]] | None = None,
         arrived_age: dict[int, int] | None = None) -> None:
    """
    Draw the walls, the load's path so far, the load and its ants at turn k.

    ``ghosts`` are ants that have just left, drawn at their last spot and
    fading: (position, direction, "knocked" or "let_go", frames since). Ants
    in ``arrived_age`` are drawn fading in for their first frames.
    """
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
    kinds = {"informed": [], "pulling": [], "holding": [], "rule": []}  # type: dict[str, list[int]]
    rule = set(row.get("rule_places") or [])  # type: ignore[call-overload]
    for i, role in enumerate(roles):
        if role == EMPTY:
            continue
        if i in rule:
            kinds["rule"].append(i)
            continue
        knows = t - joined.get(i, t) < INFORMED_SECONDS
        kinds["holding" if role == LIFTER else ("informed" if knows else "pulling")].append(i)
    ages = arrived_age or {}
    for kind, idx in kinds.items():
        for i in idx:
            alpha = FADE_IN[ages[i]] if ages.get(i, len(FADE_IN)) < len(FADE_IN) else 1.0
            way = faces[[i]] if kind == "holding" or (kind == "rule" and role == LIFTER) else pulls[[i]]
            bodies, lines = ant_shapes(here[[i]], way, 0.3)
            ax.add_collection(LineCollection(lines, colors="#2b2b2b", linewidths=0.6, zorder=3, alpha=alpha))
            ax.add_collection(PolyCollection(bodies, facecolors=COLOURS[kind], edgecolors="#2b2b2b", linewidths=0.3,
                                             zorder=4, alpha=alpha))
    for where, way, why, age in ghosts or []:
        bodies, lines = ant_shapes(where[None, :], way[None, :], 0.3)
        alpha = FADE_OUT[age]
        colour = "#d62728" if why == "knocked" else "#bdbdbd"
        ax.add_collection(LineCollection(lines, colors=colour, linewidths=0.6, zorder=5, alpha=alpha))
        ax.add_collection(PolyCollection(bodies, facecolors=colour, edgecolors=colour, linewidths=0.3, zorder=5,
                                         alpha=alpha))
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
    """Render the run's video, into its folder or to --out."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--name", default="colony.mp4", help="the video's file name in the run folder")
    parser.add_argument("--out", type=Path, help="write the video here instead of into the run folder")
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    turns = [json.loads(line) for line in (args.run / "turns.jsonl").read_text().splitlines()]
    board, load, _, _ = CONDITIONS[config["condition"]]
    brain = brain_label(config)
    scratch = tempfile.TemporaryDirectory(prefix="piano-video-")
    frames = Path(scratch.name)
    joined: dict[int, float] = {}
    previous = [EMPTY] * len(turns[0]["roles"])
    half = 0.75 * load.length
    pos, normal = sites_on_outline(load, len(turns[0]["roles"]))
    ghosts: list[tuple[np.ndarray, np.ndarray, str, int]] = []
    arrived_age: dict[int, int] = {}
    totals = {"arrived": 0, "knocked": 0, "let_go": 0}
    calls_path = args.run / "brain-calls.jsonl"
    chose_to_leave = config["brain"] != "model" or (calls_path.exists() and any(
        (json.loads(line).get("action") or [None])[0] == "let_go" for line in calls_path.read_text().splitlines()))
    for n, row in enumerate(turns + [turns[-1]] * args.fps * 2):
        k = min(n, len(turns) - 1)
        fresh = n < len(turns)
        ghosts = [(w, d, why, age + 1) for w, d, why, age in ghosts if age + 1 < len(FADE_OUT)]
        arrived_age = {i: a + 1 for i, a in arrived_age.items()}
        if fresh and k > 0:
            before = turns[k - 1]
            bx, by, bt = float(before["x"]), float(before["y"]), float(before["theta"])
            spots = np.array([bx, by]) + _rotate(pos, bt)
            ways = _rotate(normal, np.array(before["phi"], dtype=float) + bt)
            events = row.get("events")
            for i, (was, now) in enumerate(zip(before["roles"], row["roles"], strict=True)):
                if was != EMPTY and now == EMPTY:
                    if isinstance(events, dict):
                        why = "let_go" if i in events.get("let_go", []) else "knocked"
                    elif not chose_to_leave:
                        why = "knocked"
                    else:
                        why = "knocked" if swept_near_wall(board, pos[i], before, row) else "let_go"
                    ghosts.append((spots[i], ways[i], why, 0))
                    totals[why] += 1
        for i, role in enumerate(row["roles"]):
            if fresh and role != EMPTY and previous[i] == EMPTY:
                joined[i] = float(row["t"])
                arrived_age[i] = 0
                totals["arrived"] += 1
        previous = list(row["roles"])
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.45, 1]})
        fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.12, wspace=0.04)
        draw(axes[0], board, load, turns, k, joined, None, ghosts, arrived_age)
        x, y = float(row["x"]), float(row["y"])
        draw(axes[1], board, load, turns, k, joined, (x - half, x + half, y - half, y + half), ghosts, arrived_age)
        roles = np.array(row["roles"])
        pulling = int(((roles == PULLER) | (roles == 1)).sum())
        out = fully_out(board, load, float(row["x"]), float(row["y"]), float(row["theta"]))
        axes[0].set_title(f"The whole board; state {row['state']}" + ("  -  OUT!" if out else ""), fontsize=10)
        axes[1].set_title(f"Following the load, magnified: {int((roles != EMPTY).sum())} holding, {pulling} pulling\n"
                          f"so far: {totals['arrived']} arrived, {totals['knocked']} knocked off by a wall, "
                          f"{totals['let_go']} let go", fontsize=10)
        spent = f"   spent ${float(row['spent']):.2f}" if config["brain"] == "model" else ""
        group = str(config["condition"]).replace(", with skirt", " group, skirted load").replace(", no skirt", " group")
        sees = SEES.get(str(sight(config) or "grip"), "")
        fig.suptitle(f"{brain[0].upper() + brain[1:]} carrying the load ({sees})\n"
                     f"{group}, seed {config['seed']}   {int(row['t'] // 60)} min {row['t'] % 60:04.1f} s{spent}   "
                     f"(one frame a second, {args.fps}x real time)", fontsize=11)
        handles = [Line2D([], [], color=COLOURS["informed"], lw=3, label="just arrived, knows the way"),
                   Line2D([], [], color=COLOURS["pulling"], lw=3, label="pulling"),
                   Line2D([], [], color=COLOURS["holding"], lw=3, label="holding on, not pulling"),
                   Line2D([], [], color="#d62728", lw=3, label="knocked off by a wall"),
                   Line2D([], [], color="#bdbdbd", lw=3, label="let go"),
                   Line2D([], [], color="#c9a227", lw=2, label="path of the load")]
        if config.get("rule_ants"):
            handles.insert(3, Line2D([], [], color=COLOURS["rule"], lw=3, label="extra ant that is not AI"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 0.035))
        fig.text(0.5, 0.008, "Ants are drawn to scale (3 mm), but in the simulation an ant takes up no space: "
                 "only the load hits the walls.", ha="center", fontsize=9, style="italic")
        fig.savefig(frames / f"{n:05d}.png", dpi=90)
        plt.close(fig)
    video = args.out or args.run / args.name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", str(frames / "%05d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-f", "mp4", str(video)],
                   check=True)
    scratch.cleanup()
    print(video, f"{len(turns) / args.fps:.0f} s of video")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
