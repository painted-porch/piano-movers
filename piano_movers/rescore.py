"""
Score an ant's answer by what it would do to the load: rebuild the moment in the simulator and run one second.

A colony run records, after every turn, the load's pose and every place's role
and pull (``turns.jsonl``), and with each model call what the ant saw,
including the load's speed and turning (``brain-calls.jsonl``). That is
enough to rebuild the moment an ant decided: the load where it stood after
the previous turn, moving as the ant saw it move, and every other ant doing
what it did that turn. The probed ant's place is then given the answer being
scored, and the physics runs for one second.

The dead end (state b) is the short crossbar through the first slit while the
long crossbar is still behind it; leaving it means drawing the short crossbar
back. :func:`depth` measures how far its tip is past the slit, so an answer
that lowers the depth more than simply holding on would is one that helps
the load out.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from piano_movers.ants import EMPTY, LIFTER, PULLER, Params, clip_to_normal
from piano_movers.geometry import Board, Load, world_points
from piano_movers.world import World


def depth(board: Board, load: Load, pose: tuple[float, float, float]) -> float:
    """
    Return how far the short crossbar's tip is past the first slit wall's face, in cm.

    Parameters
    ----------
    board, load : Board, Load
        The puzzle.
    pose : tuple[float, float, float]
        The load's x, y and angle.

    Returns
    -------
    float
        Positive while the tip is past the face (in the dead end it always is).
    """
    x, y, theta = pose
    tip = world_points(load, np.array(x), np.array(y), np.array(theta))["L2"][0]
    return float(tip) - board.slit1


def rebuild(board: Board, load: Load, params: Params, before: dict[str, Any], after: dict[str, Any],
            sense: dict[str, Any]) -> World:
    """
    Rebuild the world as it stood when an ant decided, with every ant doing what it did that turn.

    Parameters
    ----------
    board, load, params : Board, Load, Params
        The puzzle and the ants' physics.
    before : dict[str, Any]
        The turn record before the decision (the load's pose then).
    after : dict[str, Any]
        The turn record of the decision's own turn (every place's role and pull).
    sense : dict[str, Any]
        What the ant saw, with the load's speed, heading and turning.

    Returns
    -------
    World
        Ready to run; the caller sets the probed place.
    """
    world = World(load, params, seed=0, board=board, start=(before["x"], before["y"], before["theta"]))
    colony = world.colony
    for place, role in enumerate(after["roles"]):
        if role == EMPTY:
            continue
        colony.role[place] = role
        colony.phi[place] = float(after["phi"][place])
        world.holders[place] = f"ant-{place}"
    seen = sense["view"]["load"]
    speed = float(seen["speed_mm_s"]) / 10.0
    heading = math.radians(float(seen["moving_toward_deg"] or 0.0))
    colony.body.linearVelocity = (speed * math.cos(heading) * colony.scale, speed * math.sin(heading) * colony.scale)
    colony.body.angularVelocity = math.radians(float(seen["turning_deg_s"]))
    colony._set_damping()
    return world


def one_second(board: Board, load: Load, params: Params, before: dict[str, Any], after: dict[str, Any],
               sense: dict[str, Any], action: list[Any] | None) -> tuple[float, float, float]:
    """
    Return the load's pose one second after the moment, with the probed place doing ``action``.

    Parameters
    ----------
    board, load, params : Board, Load, Params
        The puzzle and the ants' physics.
    before, after, sense : dict[str, Any]
        As for :func:`rebuild`; ``sense["place"]`` is the probed ant's place.
    action : list or None
        ``[kind, angle]``; ``None`` (no readable answer) is taken as holding on.

    Returns
    -------
    tuple[float, float, float]
        The pose after one second.
    """
    world = rebuild(board, load, params, before, after, sense)
    colony, place = world.colony, int(sense["place"])
    kind = action[0] if action else "hold"
    if kind == "let_go":
        colony.role[place] = EMPTY
        world.holders.pop(place, None)
    elif kind == "hold":
        colony.role[place] = LIFTER
        world.holders[place] = "probed"
    elif action is not None:
        colony.role[place] = PULLER
        colony.phi[place] = clip_to_normal(math.radians(float(action[1])), params)
        world.holders[place] = "probed"
    colony._set_damping()
    world.advance(1.0)
    return world.pose()
