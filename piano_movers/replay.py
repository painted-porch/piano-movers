"""
Turn a colony run's record into compact data for a self-contained replay page.

A page needs the maze, the load's shape, where each grip place sits on the
load, one ant drawn at the origin, and then, for every turn, the load's pose,
the puzzle state and each holding ant's place, kind and pull. The page draws
everything else itself, so a run of 900 turns stays small enough to embed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from piano_movers.ants import EMPTY, LIFTER, sites_on_outline
from piano_movers.drawing import ant_shapes
from piano_movers.geometry import Board, Load, polygon
from piano_movers.live import INFORMED_SECONDS
from piano_movers.states import STATES

#: The kinds of ant a frame names, by index.
KINDS = ("holding", "informed", "pulling", "rule")
#: How long a drawn ant is, in cm (real carriers are about 3 mm).
ANT_CM = 0.3


def replay_data(board: Board, load: Load, run: Path) -> dict[str, Any]:
    """
    Read a run's turns into what a replay page draws.

    Parameters
    ----------
    board, load : Board, Load
        The puzzle the run used.
    run : Path
        The run folder, with ``turns.jsonl``.

    Returns
    -------
    dict[str, Any]
        ``walls`` (x0, y0, x1, y1 boxes), ``arena`` (right end, breadth),
        ``load`` (its rectangles at the origin), ``sites`` (each place's
        position and outward angle on the load), ``ant`` (one ant at the
        origin facing +x: ``bodies`` and ``lines``), ``kinds``, ``states``,
        and ``frames``: per turn ``[x, y, theta, state index or -1, ants]``
        with each ant ``[place, kind index, pull angle from straight out in
        radians]``. A rule agent's place (mixed colonies) is kind ``rule``.
    """
    rows = [json.loads(line) for line in (run / "turns.jsonl").read_text().splitlines() if line.strip()]
    places = len(rows[0]["roles"])
    pos, normal = sites_on_outline(load, places)
    bodies, lines = ant_shapes(np.zeros((1, 2)), np.array([[1.0, 0.0]]), ANT_CM)
    joined: dict[int, float] = {}
    frames = []
    for r in rows:
        t = float(r["t"])
        rule = set(r.get("rule_places") or [])
        ants = []
        for place, role in enumerate(r["roles"]):
            if role == EMPTY:
                joined.pop(place, None)
                continue
            since = joined.setdefault(place, t)
            if place in rule:
                kind = KINDS.index("rule")
            elif role == LIFTER:
                kind = KINDS.index("holding")
            else:
                kind = KINDS.index("informed" if t - since < INFORMED_SECONDS else "pulling")
            pull = 0.0 if role == LIFTER else float(r["phi"][place])
            ants.append([place, kind, round(pull, 3)])
        state = STATES.index(r["state"]) if r["state"] in STATES else -1
        frames.append([round(float(r["x"]), 4), round(float(r["y"]), 4), round(float(r["theta"]), 4), state, ants])
    return {
        "walls": [[round(v, 4) for v in w] for w in board.walls(0.0)],
        "arena": [board.slit2 + board.wall + 1.3 * load.length, board.breadth],
        "load": [np.round(polygon(rect, 0.0, 0.0, 0.0), 4).tolist() for rect in load.body_parts()],
        "sites": [[round(float(p[0]), 4), round(float(p[1]), 4), round(math.atan2(n[1], n[0]), 4)]
                  for p, n in zip(pos, normal, strict=True)],
        "ant": {"bodies": [[[round(x, 4), round(y, 4)] for x, y in b] for b in bodies],
                "lines": [[[round(x, 4), round(y, 4)] for x, y in seg] for seg in lines]},
        "kinds": list(KINDS), "states": list(STATES), "frames": frames,
    }
