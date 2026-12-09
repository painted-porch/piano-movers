"""
The stuck-moment probe: pick recorded ant messages from a colony run and score the answers.

A colony run records every message a model ant was sent and what it answered
(``brain-calls.jsonl``), and the load's state after every turn
(``turns.jsonl``). The probe picks moments when the load sat in a chosen state,
sends the same message again to other brains, and counts what they would do.
Nothing is simulated: no load moves and no run is resumed.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from piano_movers.geometry import Board

#: The farthest an ant can pull either side of straight out (the instructions say so too).
REACH_DEG = 52.0
#: A pull counts as toward the opening when it points within this angle of it.
TOWARD_DEG = 45.0


def load_moments(run: Path, states: set[str]) -> list[dict[str, Any]]:
    """
    Return every answered model call of a run made while the load was in one of ``states``.

    Parameters
    ----------
    run : Path
        The run folder.
    states : set[str]
        The puzzle states to keep, for example ``{"b"}`` for the dead end.

    Returns
    -------
    list[dict[str, Any]]
        One entry per call: the run's name, its turn, agent, state, the
        message sent, what the ant sensed, and the action it chose.
    """
    state = {}
    for line in (run / "turns.jsonl").read_text().splitlines():
        row = json.loads(line)
        state[row["turn"]] = row["state"]
    found = []
    for line in (run / "brain-calls.jsonl").read_text().splitlines():
        call = json.loads(line)
        where = state.get(call["turn"])
        if where in states and call.get("ok") and call.get("action"):
            found.append({"run": run.name, "turn": call["turn"], "agent": call["agent"], "state": where,
                          "prompt": call["prompt"], "sense": call["sense"], "action": call["action"]})
    return found


def pick(moments: list[dict[str, Any]], k: int, seed: int) -> list[dict[str, Any]]:
    """
    Pick ``k`` moments at random, at most one per turn, in turn order.

    Parameters
    ----------
    moments : list[dict[str, Any]]
        Candidates from :func:`load_moments`.
    k : int
        How many to pick; all of them when there are fewer distinct turns.
    seed : int
        Seeds the choice, so the same moments are picked again.

    Returns
    -------
    list[dict[str, Any]]
        The picked moments.
    """
    by_turn: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for m in moments:
        by_turn.setdefault((m["run"], m["turn"]), []).append(m)
    rng = np.random.default_rng(seed)
    keys = sorted(by_turn)
    chosen = sorted(rng.choice(len(keys), size=min(k, len(keys)), replace=False).tolist())
    return [by_turn[keys[i]][int(rng.integers(len(by_turn[keys[i]])))] for i in chosen]


def pull_world_deg(sense: dict[str, Any], angle_deg: float) -> float:
    """
    Turn a pull's angle, measured from straight out at the ant's place, into arena degrees.

    Parameters
    ----------
    sense : dict[str, Any]
        What the ant sensed; must carry ``facing_world_deg`` (load or board vision).
    angle_deg : float
        The pull it chose, clipped to its reach as the world clips it.

    Returns
    -------
    float
        The pull's direction on the arena, in degrees counter-clockwise from +x.
    """
    return float(sense["facing_world_deg"]) + max(-REACH_DEG, min(REACH_DEG, angle_deg))


def toward_opening(sense: dict[str, Any], action: list[Any] | None, board: Board) -> bool | None:
    """
    Say whether a pull points toward the middle of the first wall's opening.

    Parameters
    ----------
    sense : dict[str, Any]
        What the ant sensed, with the shared view (load or board vision).
    action : list or None
        ``[kind, angle]`` as recorded.
    board : Board
        The arena.

    Returns
    -------
    bool or None
        ``None`` for anything but a pull; otherwise whether the pull is within
        :data:`TOWARD_DEG` of the direction from the load's centre to the
        middle of the first opening.
    """
    if not action or action[0] != "pull":
        return None
    cx, cy = sense["view"]["load"]["centre_cm"]
    target = math.degrees(math.atan2(board.breadth / 2 - cy, board.slit1 + board.wall / 2 - cx))
    diff = (pull_world_deg(sense, float(action[1])) - target + 180) % 360 - 180
    return abs(diff) <= TOWARD_DEG


def tally(actions: list[list[Any] | None], toward: list[bool | None]) -> dict[str, int]:
    """
    Count what a set of answers chose.

    Parameters
    ----------
    actions : list
        Each answer's ``[kind, angle]``, or ``None`` when it had no readable action.
    toward : list
        For each answer, :func:`toward_opening`.

    Returns
    -------
    dict[str, int]
        ``asked``, ``pull``, ``hold``, ``let_go``, ``no_answer`` and
        ``pull_toward_opening``.
    """
    kinds = Counter(a[0] if a else "no_answer" for a in actions)
    return {"asked": len(actions), "pull": kinds["pull"], "hold": kinds["hold"], "let_go": kinds["let_go"],
            "no_answer": kinds["no_answer"], "pull_toward_opening": sum(t is True for t in toward)}
