"""
Free colonies for robustness sweeps: rule-driven ants on an in-memory board, no Marcus and no model.

A colony here is played exactly as a step 7 colony is (:class:`piano_movers.turns.TurnRunner`,
one decision per holding ant per turn), on :class:`piano_movers.board.MemoryBoard` instead
of a Marcus kernel. With the same seed and the paper's rule it lands on the same turn as the
Marcus runs of step 9 (checked for seeds 1 to 5), so a sweep can change one setting at a time
for nothing.

Besides the settings the AI colonies fixed by choice (number of agents, turn length, how long
a new ant knows the way), two knobs stand in for what the AI ants did differently under the
wider visions:

- ``hold_extra``: each pull the rule chooses is turned into holding on with this
  probability, to see whether holding as often as the load-vision ants did is enough
  by itself to stall a colony;
- ``informed_seconds``: how long a new ant pulls toward the next opening; very long
  stands in for an ant that always sees where the opening is.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from piano_movers.ants import Params
from piano_movers.board import MemoryBoard
from piano_movers.geometry import Board, Load
from piano_movers.rule_turns import dice_decide, rule_decide
from piano_movers.states import STATES, fully_out, state_arrays
from piano_movers.turns import TurnRunner
from piano_movers.world import Action, GripSense, World

Decide = Callable[[str, GripSense], Action]


@dataclass(frozen=True)
class Arm:
    """
    One setting of a free colony.

    Attributes
    ----------
    name : str
        A label for the arm.
    brain : str
        ``"rule"`` (the paper's model ant, :func:`rule_decide`) or ``"dice"`` (pure chance).
    agents : int
        Agents available to carry; step 7 used 30.
    turn_seconds : float
        Simulated seconds per turn; step 7 used 1.
    informed_seconds : float or None
        How long a new ant knows the way; ``None`` keeps the paper's 1 / k_forget (about 11 s).
    hold_extra : float
        Probability that a pull the rule chose is turned into holding on.
    horizon_seconds : float
        Simulated seconds before the colony is stopped; step 7 used 900 turns of 1 s.
    """

    name: str
    brain: str = "rule"
    agents: int = 30
    turn_seconds: float = 1.0
    informed_seconds: float | None = None
    hold_extra: float = 0.0
    horizon_seconds: float = 900.0


def thinned(decide: Decide, hold_extra: float, rng: np.random.Generator) -> Decide:
    """
    Return a decision that turns each pull into holding on with probability ``hold_extra``.

    Parameters
    ----------
    decide : Decide
        The decision to thin.
    hold_extra : float
        Probability, from 0 to 1, that a pull becomes a hold.
    rng : np.random.Generator
        Its own random draws, separate from ``decide``'s, so that ``hold_extra = 0``
        leaves every other choice exactly as it was.

    Returns
    -------
    Decide
        ``decide``'s choice, with some pulls replaced by holding on.
    """
    if not 0.0 <= hold_extra <= 1.0:
        raise ValueError("hold_extra must be between 0 and 1")

    def thin(agent: str, sense: GripSense) -> Action:
        action = decide(agent, sense)
        draw = rng.random()
        return Action("hold") if action.kind == "pull" and draw < hold_extra else action

    return thin


def counted(decide: Decide, tally: Counter[str]) -> Decide:
    """
    Return a decision that counts what it chooses.

    Parameters
    ----------
    decide : Decide
        The decision to count.
    tally : Counter[str]
        Incremented by the kind of each action chosen.

    Returns
    -------
    Decide
        The same decision.
    """

    def count(agent: str, sense: GripSense) -> Action:
        action = decide(agent, sense)
        tally[action.kind] += 1
        return action

    return count


def free_colony(board: Board, load: Load, params: Params, arm: Arm, seed: int) -> dict[str, Any]:
    """
    Play one rule-driven colony on an in-memory board and return its outcome.

    Parameters
    ----------
    board, load, params : Board, Load, Params
        The puzzle and the ants' physics.
    arm : Arm
        The setting.
    seed : int
        Seeds the world, the arrivals and the rule, as ``step7_ai_run.py --seed`` does.

    Returns
    -------
    dict[str, Any]
        ``arm``, ``seed``, ``solved``, ``solved_seconds`` (simulated, or ``None``),
        ``turns``, ``states_in_order``, ``dead_end_seconds``, ``actions`` (counts by kind),
        ``hold_share`` (holds among pulls and holds) and ``max_holders``.
    """
    world = World(load, params, seed=seed, board=board, start=(board.slit1 / 2, board.breadth / 2, 0.0),
                  informed_seconds=arm.informed_seconds)
    rng = np.random.default_rng(seed)
    play = dice_decide if arm.brain == "dice" else rule_decide
    dt = arm.turn_seconds

    def rule(agent: str, sense: GripSense) -> Action:
        return play(sense, params, rng, dt)

    tally: Counter[str] = Counter()
    decide = counted(thinned(rule, arm.hold_extra, np.random.default_rng(seed + 100_000)), tally)
    memory = MemoryBoard()
    agents = [f"ant-{i:03d}" for i in range(arm.agents)]
    runner = TurnRunner(world, memory, agents, decide, seed=seed, turn_seconds=dt)
    runner.opened.add(0)
    memory.open_grip(0)
    states: list[str] = []
    dead_end, solved_at, max_holders = 0, None, 0
    for _ in range(round(arm.horizon_seconds / dt)):
        runner.turn()
        x, y, theta = world.pose()
        where = int(state_arrays(board, load, np.array(x), np.array(y), np.array(theta)))
        state = STATES[where] if where >= 0 else None
        if state and (not states or states[-1] != state):
            states.append(state)
        dead_end += state == "b"
        max_holders = max(max_holders, len(world.holders))
        if fully_out(board, load, x, y, theta):
            solved_at = runner.turn_number * dt
            break
    pulls_holds = tally["pull"] + tally["hold"]
    return {"arm": arm.name, "seed": seed, "solved": solved_at is not None, "solved_seconds": solved_at,
            "turns": runner.turn_number, "states_in_order": "".join(states), "dead_end_seconds": dead_end * dt,
            "actions": dict(tally), "hold_share": tally["hold"] / pulls_holds if pulls_holds else math.nan,
            "max_holders": max_holders}
