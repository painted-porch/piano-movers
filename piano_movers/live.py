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
import re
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
#: A run with no result whose turn record has not grown for this long has stopped.
STALE_SECONDS = 120.0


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


def lanes(roots: list[Path], prefixes: list[str]) -> dict[str, list[Path]]:
    """
    Group batches' run folders into lanes, one per setting, with its seeds in order.

    Parameters
    ----------
    roots : list[Path]
        The folders that hold the run folders.
    prefixes : list[str]
        Only folders whose names start with one of these belong; lanes are
        ordered by prefix, then by vision (grip, load, board), then by name.

    Returns
    -------
    dict[str, list[Path]]
        For each lane, named by its folders' common name without
        ``-seedN``, its started run folders in seed order. A run counts as
        started once it has a ``config.json`` and a ``turns.jsonl``.
    """
    found: dict[str, list[tuple[int, Path]]] = {}
    rank: dict[str, tuple[int, int, str]] = {}
    order = {v: i for i, v in enumerate(VISIONS)}
    for root in roots:
        for run in root.iterdir() if root.exists() else []:
            which = next((i for i, prefix in enumerate(prefixes) if run.name.startswith(prefix)), None)
            if which is None or not (run / "config.json").exists() or not (run / "turns.jsonl").exists():
                continue
            config = _config(run)
            key = re.sub(r"-seed\d+$", "", run.name)
            found.setdefault(key, []).append((int(config["seed"]), run))
            rank[key] = (which, order.get(str(config.get("vision", "grip")), len(order)), key)
    return {key: [run for _, run in sorted(found[key])] for key in sorted(found, key=lambda k: rank[k])}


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
        lines and kind (``"rule"`` for a place a rule agent holds in a mixed
        colony), and ``window``, a box half again as wide as tall that follows the load.
    """
    last = rows[-1]
    x, y, theta = float(last["x"]), float(last["y"]), float(last["theta"])
    roles = last["roles"]
    pos, normal = sites_on_outline(load, len(roles))
    here = np.array([x, y]) + _rotate(pos, theta)
    pulls = _rotate(normal, np.array(last["phi"], dtype=float) + theta)
    faces = _rotate(normal, theta)
    ants = []
    rule_places = set(last.get("rule_places") or [])
    for i, kind in enumerate(ant_kinds(rows)):
        if kind is None:
            continue
        way = faces[[i]] if kind == "holding" else pulls[[i]]
        if i in rule_places:
            kind = "rule"
        bodies, lines = ant_shapes(here[[i]], way, 0.3)
        ants.append({"kind": kind, "bodies": [[list(p) for p in b] for b in bodies],
                     "lines": [[list(p) for p in seg] for seg in lines]})
    step = max(1, len(rows) // TRAIL_POINTS)
    trail = [[float(r["x"]), float(r["y"])] for r in rows[::step]] + [[x, y]]
    half, tall = 0.75 * load.length, 0.5 * load.length
    return {
        "walls": [list(w) for w in board.walls(0.0)],
        "arena": [board.slit2 + board.wall + 1.3 * load.length, board.breadth],
        "load": [polygon(rect, x, y, theta).tolist() for rect in load.body_parts()],
        "trail": trail, "ants": ants, "window": [x - half, x + half, y - tall, y + tall],
    }


def outcome(run: Path, now: float) -> str:
    """
    Say in a few words how a run ended, or that it is still going.

    Parameters
    ----------
    run : Path
        The run folder.
    now : float
        The current time, in seconds since the epoch.

    Returns
    -------
    str
        ``"solved"``, ``"spending cap"``, ``"max turns"`` or another reason
        from ``results.json``; ``"running"`` while the turn record is still
        growing; ``"stopped early"`` for a run with no result whose record
        has not grown for :data:`STALE_SECONDS` (one stopped by hand).
    """
    result = _result(run)
    if result is not None:
        return str(result["stopped_by"]).split(":")[0]
    if now - (run / "turns.jsonl").stat().st_mtime > STALE_SECONDS:
        return "stopped early"
    return "running"


THINKING_LABELS = {"disabled": "off", "high": "high"}
"""How a run's thinking setting is named; any other setting is the model's default, thinking on."""


def brain(config: dict[str, Any]) -> str:
    """
    Name what drove a run's ants, for a reader.

    Parameters
    ----------
    config : dict[str, Any]
        The run's saved settings.

    Returns
    -------
    str
        For example ``"Haiku 5.5, thinking off"``, ``"Haiku 5.5, thinking off,
        plus 3 dice-rolling ants"``, ``"rule ants (no model)"`` or
        ``"pure-chance ants (no model)"``.
    """
    model = config.get("model")
    if config.get("brain") == "dice":
        return "pure-chance ants (no model)"
    if config.get("brain") == "rule" or not model:
        return "rule ants (no model)"
    name = str(model).removeprefix("claude-").replace("-", " ", 1).replace("-", ".").title()
    label = f"{name}, thinking {THINKING_LABELS.get(str(config.get('thinking')), 'on')}"
    extra = extra_ants(config)
    return f"{label}, {extra}" if extra else label


def sight(config: dict[str, Any]) -> str | None:
    """
    Name what a run's ants are shown, for a reader.

    Parameters
    ----------
    config : dict[str, Any]
        The run's saved settings.

    Returns
    -------
    str or None
        ``"none"`` for rule and pure-chance ants, which decide without reading
        any view whatever vision the settings name; otherwise the vision
        setting, or None for a run made before the setting existed.
    """
    if config.get("brain") in ("rule", "dice"):
        return "none"
    return config.get("vision")


def extra_ants(config: dict[str, Any]) -> str | None:
    """
    Describe a mixed colony's non-AI ants, for a reader.

    Parameters
    ----------
    config : dict[str, Any]
        The run's saved settings.

    Returns
    -------
    str or None
        For example ``"plus 3 dice-rolling ants"``; ``None`` for a colony
        with no rule agents.
    """
    count = int(config.get("rule_ants") or 0)
    if not count:
        return None
    return f"plus {count} {'dice-rolling ants' if config.get('rule_kind') == 'dice' else 'ants that only hold on'}"


def scale(config: dict[str, Any]) -> str | None:
    """
    Describe a run on the paper's large load, for a reader.

    Parameters
    ----------
    config : dict[str, Any]
        The run's saved settings.

    Returns
    -------
    str or None
        For example ``"large load, 100 agents"``; ``None`` for a run on the
        small load, the usual kind.
    """
    if not str(config.get("condition", "")).startswith("large"):
        return None
    return f"large load, {config['agents']} agents"


def view(run: Path, rows: list[dict[str, Any]], board: Board, load: Load, now: float) -> dict[str, Any]:
    """
    Describe one run as it stood at the last of ``rows``.

    Parameters
    ----------
    run : Path
        The run folder.
    rows : list[dict[str, Any]]
        Its turns up to the moment shown; must not be empty.
    board, load : Board, Load
        The puzzle.
    now : float
        The current time, in seconds since the epoch.

    Returns
    -------
    dict[str, Any]
        The run's settings, the turn shown, its state, spend, status (see
        :func:`outcome`), whether the load is fully out, holder and puller
        counts, event totals up to that turn (``None`` for a run made before
        events were recorded) and :func:`scene`.
    """
    config = _config(run)
    totals: dict[str, int] | None = None
    if "events" in rows[-1]:
        totals = {"arrived": 0, "knocked": 0, "let_go": 0}
        for r in rows:
            for key in totals:
                totals[key] += len((r.get("events") or {}).get(key, []))
    last = rows[-1]
    kinds = ant_kinds(rows)
    return {
        "run": run.name, "lane": re.sub(r"-seed\d+$", "", run.name), "vision": sight(config), "seed": config["seed"], "brain": brain(config),
        "extra": extra_ants(config), "scale": scale(config),
        "model": config.get("model"), "cap": config.get("cap_usd"), "max_turns": config.get("max_turns"),
        "turn": last["turn"], "t": last["t"], "state": last["state"], "spent": last["spent"],
        "status": outcome(run, now),
        "out": fully_out(board, load, float(last["x"]), float(last["y"]), float(last["theta"])),
        "holding": sum(k is not None for k in kinds), "pulling": sum(k in ("pulling", "informed") for k in kinds),
        "totals": totals, "scene": scene(board, load, rows),
    }


def panel(runs: list[Path], logs: dict[Path, TurnLog], board: Board, load: Load, now: float) -> dict[str, Any]:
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
    now : float
        The current time, in seconds since the epoch.

    Returns
    -------
    dict[str, Any]
        :func:`view` of the current seed (the first without a result, else
        the last), and ``finished``, one entry per other finished seed.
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
            finished.append({"run": run.name, "seed": int(_config(run)["seed"]), "stopped_by": outcome(run, now),
                             "turns": result["turns"], "spent": result["spent_usd"], "path": result["path_dcor"]})
    rows = logs.setdefault(current, TurnLog(current / "turns.jsonl")).refresh()
    return {**view(current, rows, board, load, now), "finished": finished}


def catalogue(roots: list[Path], logs: dict[Path, TurnLog], now: float) -> list[dict[str, Any]]:
    """
    List every run under ``roots`` that has a turn record, newest first.

    Parameters
    ----------
    roots : list[Path]
        The folders that hold the run folders.
    logs : dict[Path, TurnLog]
        Turn readers kept between calls; filled as needed.
    now : float
        The current time, in seconds since the epoch.

    Returns
    -------
    list[dict[str, Any]]
        One entry per run: its folder name, what drove it, vision, seed,
        status, turns and spend (from the result once the run has one, since
        the turn record can lack the last turn), the load's path length when
        it has a result, and when its record last grew.
    """
    found = []
    for run in [run for root in roots if root.exists() for run in root.iterdir()]:
        if not (run / "config.json").exists() or not (run / "turns.jsonl").exists():
            continue
        rows = logs.setdefault(run, TurnLog(run / "turns.jsonl")).refresh()
        if not rows:
            continue
        config, result = _config(run), _result(run)
        found.append({"run": run.name, "brain": brain(config), "vision": sight(config),
                      "scale": scale(config), "seed": config["seed"], "status": outcome(run, now),
                      "turns": result["turns"] if result else len(rows),
                      "spent": result["spent_usd"] if result else rows[-1]["spent"],
                      "path": result["path_dcor"] if result else None,
                      "updated": (run / "turns.jsonl").stat().st_mtime})
    return sorted(found, key=lambda entry: -entry["updated"])
