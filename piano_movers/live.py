"""
Live view of step 7 colony runs: read each run's turn record as it grows and describe what to draw.

A run writes one JSON line per turn to ``turns.jsonl`` (see
``scripts/step7_ai_run.py``). This module reads those lines as they arrive,
groups runs into lanes by vision setting, and turns the newest turn of each
lane's current seed into plain shapes (walls, the load, the ants, the load's
path) that a web page can draw. It never writes into a run folder, so watching
cannot disturb a run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from piano_movers.ants import EMPTY, LIFTER, _rotate, sites_on_outline
from piano_movers.drawing import ant_shapes
from piano_movers.geometry import Board, Load, polygon
from piano_movers.states import fully_out

#: How long a newly arrived ant still knows the way: 1 / k_forget seconds (Supplementary Table S5).
INFORMED_SECONDS = 1 / 0.09
#: The order lanes are shown in.
VISIONS = ("grip", "load", "board")
#: At most this many points of the load's path are sent to the page.
TRAIL_POINTS = 1500


class TurnLog:
    """
    Read a turn record as it grows, keeping the rows read so far.

    Parameters
    ----------
    path : Path
        The run's ``turns.jsonl``.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.partial = ""
        self.rows: list[dict[str, Any]] = []

    def refresh(self) -> list[dict[str, Any]]:
        """
        Read any complete lines written since the last refresh.

        Returns
        -------
        list[dict[str, Any]]
            Every row read so far. A half-written last line is held back
            until it is complete. A file that shrank is read again from the
            start.
        """
        if not self.path.exists():
            return self.rows
        if self.path.stat().st_size < self.offset:
            self.offset, self.partial, self.rows = 0, "", []
        with self.path.open("rb") as source:
            source.seek(self.offset)
            data = source.read()
        self.offset += len(data)
        lines = (self.partial + data.decode("utf-8")).split("\n")
        self.partial = lines.pop()
        self.rows.extend(json.loads(line) for line in lines if line.strip())
        return self.rows


def ant_kinds(rows: list[dict[str, Any]]) -> list[str | None]:
    """
    Name what each place's ant is doing at the newest turn.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        The run's turns so far, oldest first; must not be empty.

    Returns
    -------
    list[str | None]
        For each place: ``None`` when empty, ``"holding"`` for an ant holding
        on without pulling, ``"informed"`` for a puller that arrived less than
        :data:`INFORMED_SECONDS` ago and so still knows the way, and
        ``"pulling"`` for any other puller.
    """
    last = rows[-1]
    now = float(last["t"])
    kinds: list[str | None] = []
    for i, role in enumerate(last["roles"]):
        if role == EMPTY:
            kinds.append(None)
            continue
        if role == LIFTER:
            kinds.append("holding")
            continue
        joined = now
        for earlier in reversed(rows):
            if earlier["roles"][i] == EMPTY:
                break
            joined = float(earlier["t"])
        kinds.append("informed" if now - joined < INFORMED_SECONDS else "pulling")
    return kinds


def _config(run: Path) -> dict[str, Any]:
    """Return a run's saved settings."""
    config: dict[str, Any] = json.loads((run / "config.json").read_text())
    return config


def _result(run: Path) -> dict[str, Any] | None:
    """Return a run's result, or ``None`` while it is still running."""
    path = run / "results.json"
    if not path.exists():
        return None
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def lanes(root: Path, prefix: str) -> dict[str, list[Path]]:
    """
    Group a batch's run folders into lanes by vision setting.

    Parameters
    ----------
    root : Path
        The folder that holds the run folders.
    prefix : str
        Only folders whose names start with this belong to the batch.

    Returns
    -------
    dict[str, list[Path]]
        For each vision setting with at least one started run, its run
        folders in seed order. A run counts as started once it has a
        ``config.json`` and a ``turns.jsonl``.
    """
    found: dict[str, list[tuple[int, Path]]] = {}
    for run in root.glob(prefix + "*"):
        if not (run / "config.json").exists() or not (run / "turns.jsonl").exists():
            continue
        config = _config(run)
        found.setdefault(str(config.get("vision", "grip")), []).append((int(config["seed"]), run))
    order = {v: i for i, v in enumerate(VISIONS)}
    return {vision: [run for _, run in sorted(runs)]
            for vision, runs in sorted(found.items(), key=lambda item: order.get(item[0], len(order)))}


def scene(board: Board, load: Load, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Describe the newest turn as plain shapes in board units.

    Parameters
    ----------
    board, load : Board, Load
        The puzzle.
    rows : list[dict[str, Any]]
        The run's turns so far; must not be empty.

    Returns
    -------
    dict[str, Any]
        ``walls`` as (x0, y0, x1, y1) boxes, ``arena`` (its right end and
        breadth), ``load`` as polygons, ``trail`` as the load's path,
        ``ants`` as one entry per holding ant with its body outlines, leg
        lines and kind, and ``window``, a square that follows the load.
    """
    last = rows[-1]
    x, y, theta = float(last["x"]), float(last["y"]), float(last["theta"])
    roles = last["roles"]
    pos, normal = sites_on_outline(load, len(roles))
    here = np.array([x, y]) + _rotate(pos, theta)
    pulls = _rotate(normal, np.array(last["phi"], dtype=float) + theta)
    faces = _rotate(normal, theta)
    ants = []
    for i, kind in enumerate(ant_kinds(rows)):
        if kind is None:
            continue
        way = faces[[i]] if kind == "holding" else pulls[[i]]
        bodies, lines = ant_shapes(here[[i]], way, 0.3)
        ants.append({"kind": kind, "bodies": [[list(p) for p in b] for b in bodies],
                     "lines": [[list(p) for p in seg] for seg in lines]})
    step = max(1, len(rows) // TRAIL_POINTS)
    trail = [[float(r["x"]), float(r["y"])] for r in rows[::step]] + [[x, y]]
    half = 0.75 * load.length
    return {
        "walls": [list(w) for w in board.walls(0.0)],
        "arena": [board.slit2 + board.wall + 1.3 * load.length, board.breadth],
        "load": [polygon(rect, x, y, theta).tolist() for rect in load.body_parts()],
        "trail": trail, "ants": ants, "window": [x - half, x + half, y - half, y + half],
    }


def panel(runs: list[Path], logs: dict[Path, TurnLog], board: Board, load: Load) -> dict[str, Any]:
    """
    Describe one lane: its current seed in full, and its finished seeds in brief.

    Parameters
    ----------
    runs : list[Path]
        The lane's run folders in seed order (from :func:`lanes`).
    logs : dict[Path, TurnLog]
        Turn readers kept between calls, one per run folder; filled as needed.
    board, load : Board, Load
        The puzzle.

    Returns
    -------
    dict[str, Any]
        The current seed's settings, turn, state, spend, status (``"running"``
        or how it stopped), whether the load is fully out, holder and puller
        counts, event totals and :func:`scene`; and ``finished``, one entry per
        other finished seed.
    """
    current = runs[-1]
    for run in runs:
        if _result(run) is None:
            current = run
            break
    finished = []
    for run in runs:
        result = _result(run)
        if run != current and result is not None:
            finished.append({"seed": int(_config(run)["seed"]), "stopped_by": result["stopped_by"],
                             "turns": result["turns"], "spent": result["spent_usd"],
                             "path": result["path_dcor"]})
    log = logs.setdefault(current, TurnLog(current / "turns.jsonl"))
    rows = log.refresh()
    config = _config(current)
    result = _result(current)
    totals = {"arrived": 0, "knocked": 0, "let_go": 0}
    for r in rows:
        for key in totals:
            totals[key] += len((r.get("events") or {}).get(key, []))
    last = rows[-1]
    kinds = ant_kinds(rows)
    return {
        "run": current.name, "vision": config.get("vision", "grip"), "seed": config["seed"],
        "model": config.get("model"), "cap": config.get("cap_usd"), "max_turns": config.get("max_turns"),
        "turn": last["turn"], "t": last["t"], "state": last["state"], "spent": last["spent"],
        "status": "running" if result is None else result["stopped_by"],
        "out": fully_out(board, load, float(last["x"]), float(last["y"]), float(last["theta"])),
        "holding": sum(k is not None for k in kinds), "pulling": sum(k in ("pulling", "informed") for k in kinds),
        "totals": totals, "scene": scene(board, load, rows), "finished": finished,
    }
