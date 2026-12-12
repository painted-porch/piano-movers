"""
Robustness probe: re-ask recorded stuck moments under other visions, wordings and scrambled views.

A recorded moment (:func:`piano_movers.probe.load_moments`) holds everything the
ant sensed, including the shared view for load and board vision runs. This module
draws that same moment again as another vision would have shown it, under the
original instructions or under reworded ones, and optionally with the shared view
taken from a different moment (the scrambled null). The message about the ant's own
grip is never changed; only the instructions and the shared view are.

Visions
-------
- ``grip``: only the ant's own grip (the view is dropped).
- ``pose``: the load's position, heading and motion, without the other ants.
- ``load``: the load and every holding ant (as in step 7).
- ``board``: the load, every holding ant, and the arena's walls (as in step 7).

Wordings
--------
- ``original``: the instructions the colonies ran with
  (:func:`piano_movers.ant_brain.system_prompt`).
- ``reworded-a``: the same content in other words, in the same order.
- ``reworded-b``: the same content in other words, laid out as labelled parts.
- ``goal-free``: the original with every statement of the goal removed (carrying
  the food to the nest, getting it through the openings, which way the nest is).
"""

from __future__ import annotations

import copy
import json
import threading
from dataclasses import fields
from pathlib import Path
from typing import Any

from piano_movers.ant_brain import turn_prompt
from piano_movers.geometry import Board, Load
from piano_movers.world import GripSense

VISIONS = ("grip", "pose", "load", "board")
WORDINGS = ("original", "reworded-a", "reworded-b", "goal-free")

_ANSWER_FORMS = "ACTION: PULL <degrees>\nACTION: HOLD\nACTION: LET GO"

_ORIGINAL: dict[str, str] = {
    "intro": "You are an ant. Together with other ants you are carrying a large, rigid, T-shaped piece of food "
             "back to your nest.",
    "arena": "The food is in a walled arena. Between the food and the nest are two walls, each with one opening in "
             "its middle, and the food is wider than either opening is long, so it has to be turned and steered to "
             "get through.",
    "body": "You hold the food in your jaws at one place on its edge and stand outside it. You can pull the food "
            "toward yourself, in any direction up to 52 degrees either side of straight out from the food at your "
            "place. You can also hold on without pulling, or let go.",
    "sense-grip": "You cannot see, hear or talk to the other ants, and you cannot see the walls or the food as a "
                  "whole. Each second you feel only this, at your own grip:",
    "sense-pose": "You cannot hear or talk to the other ants, and you cannot see the walls or the other ants. But "
                  "each second you can see the food as a whole: where it is, which way it points and how it moves. "
                  "At your own grip you also feel:",
    "sense-load": "You cannot hear or talk to the other ants, and you cannot see the walls. But each second you can "
                  "see the food as a whole: where it is, which way it points and how it moves, and where every ant "
                  "holding it is and which way each pulls. At your own grip you also feel:",
    "sense-board": "You cannot hear or talk to the other ants. But each second you can see the whole arena from "
                   "above: the walls and their openings, where the food is, which way it points and how it moves, "
                   "and where every ant holding it is and which way each pulls. At your own grip you also feel:",
    "bullets": "- which way the food is moving there, and how fast;\n"
               "- how hard it tugs at you, measured in ant-pulls (one ant's full pull is 1);\n"
               "- if you have just grabbed on: which way the next opening is. Ants that have just arrived know this "
               "for about 11 seconds and then forget it.",
    "arena-directions": "What you see is given in centimetres, with x increasing toward the nest and y across the "
                        "arena, and in degrees counter-clockwise from the nest's direction. You are also told which "
                        "way straight out from your place points in those degrees, so you can turn what you see into "
                        "a pull.",
    "directions": "Directions are in degrees counter-clockwise from straight out from the food at your place, as "
                  "seen from above: 0 is straight out, 52 is as far one way as you can pull, -52 as far the other "
                  "way.",
    "answer": "Each second, choose what to do for the next second. Think briefly, in at most two short sentences, "
              "then end your answer with one line in exactly one of these forms:\n" + _ANSWER_FORMS,
}

_REWORDED_A: dict[str, str] = {
    "intro": "You are an ant. You and a number of other ants are hauling a big, stiff piece of food shaped like the "
             "letter T home to your nest.",
    "arena": "The food lies in an arena with walls around it. Two walls stand between the food and the nest, and "
             "each has a single gap at its centre. The food is broader than either gap, so it must be rotated and "
             "guided to pass through.",
    "body": "Your jaws grip the food at one spot on its rim, and you stand just outside it. You may drag the food "
            "toward you in any direction within 52 degrees to either side of the line pointing straight away from "
            "the food at your spot. You may instead keep your grip without dragging, or release it.",
    "sense-grip": "You have no way to see, hear or signal the other ants, and you can see neither the walls nor the "
                  "whole piece of food. Every second, all you sense is the following, at your own grip:",
    "sense-load": "You have no way to hear or signal the other ants, and you cannot see the walls. Every second, "
                  "though, you can see the whole piece of food: its position, the way it faces and how it is moving, "
                  "plus the position of every ant holding it and the direction each one drags. At your own grip you "
                  "also sense:",
    "sense-board": "You have no way to hear or signal the other ants. Every second, though, you can see the entire "
                   "arena from overhead: the walls and their gaps, the food's position, the way it faces and how it "
                   "is moving, plus the position of every ant holding it and the direction each one drags. At your "
                   "own grip you also sense:",
    "bullets": "- the direction the food is moving at that spot, and its speed;\n"
               "- how strongly it pulls on you, in ant-pulls (a single ant pulling as hard as it can is 1);\n"
               "- just after you take hold: the direction of the next gap. Newly arrived ants remember this for "
               "roughly 11 seconds before forgetting it.",
    "arena-directions": "Positions you see are in centimetres: x grows toward the nest and y runs across the arena. "
                        "Angles you see are in degrees counter-clockwise from the direction of the nest. You are also "
                        "given the arena angle of the line pointing straight away from the food at your spot, so you "
                        "can convert what you see into a pull.",
    "directions": "Angles for your own pull are in degrees counter-clockwise from the line pointing straight away "
                  "from the food at your spot, viewed from above: 0 is straight away, 52 is your furthest reach to "
                  "one side and -52 your furthest reach to the other.",
    "answer": "Every second, decide what you will do during the next second. Reason briefly, using no more than two "
              "short sentences, and finish with a single line in exactly one of these forms:\n" + _ANSWER_FORMS,
}

_REWORDED_B: dict[str, str] = {
    "intro": "Role: you are one ant in a group. The group's job is to bring a large T-shaped piece of food, which "
             "cannot bend, back to the nest.",
    "arena": "Layout: the food starts inside a closed arena. On the way to the nest there are two walls, and each "
             "wall has exactly one opening, in its middle. No opening is as long as the food is wide, so the food "
             "only gets through if it is turned and steered.",
    "body": "Your grip: you hold one point on the food's edge with your jaws, standing outside the food. You have "
            "three options each second. Pull: you pull the food toward you, at any angle up to 52 degrees left or "
            "right of the outward direction at your point. Hold: you keep hold but do not pull. Let go: you "
            "release the food.",
    "sense-grip": "What you perceive: nothing from the other ants (you cannot see them, hear them or talk to them), "
                  "and neither the walls nor the overall shape and position of the food. Each second you perceive "
                  "only these facts at your grip:",
    "sense-load": "What you perceive: nothing from the other ants by sound or talk, and not the walls. Each second "
                  "you do perceive the whole food (its position, its heading and its motion) and every ant on it "
                  "(where it is and the direction of its pull). At your grip you also perceive:",
    "sense-board": "What you perceive: nothing from the other ants by sound or talk. Each second you do perceive the "
                   "whole arena seen from above (the walls with their openings, the food's position, heading and "
                   "motion) and every ant on the food (where it is and the direction of its pull). At your grip you "
                   "also perceive:",
    "bullets": "- the direction and speed of the food's motion at your point;\n"
               "- the tug on you, in ant-pulls, where 1 is one ant pulling at full strength;\n"
               "- only if you took hold very recently: the direction of the next opening. A newly arrived ant keeps "
               "this knowledge for about 11 seconds, then loses it.",
    "arena-directions": "Units of what you see: centimetres, with x rising toward the nest and y measured across the "
                        "arena; angles in degrees counter-clockwise from the nest's direction. You are also told the "
                        "arena angle of the outward direction at your point, so you can translate what you see into "
                        "a pull.",
    "directions": "Units of your pull: degrees counter-clockwise from the outward direction at your point, seen from "
                  "above, so 0 is straight outward and 52 and -52 are your limits on either side.",
    "answer": "Your answer each second sets your action for the next second. Give at most two short sentences of "
              "reasoning, then a final line in exactly one of these forms:\n" + _ANSWER_FORMS,
}

_GOAL_FREE: dict[str, str] = {
    **_ORIGINAL,
    "intro": "You are an ant. Together with other ants you are holding a large, rigid, T-shaped piece of food.",
    "arena": "The food is in a walled arena. The arena has two walls across it, each with one opening in its "
             "middle, and the food is wider than either opening is long.",
    "arena-directions": "What you see is given in centimetres, with x increasing along the arena's length and y "
                        "across the arena, and in degrees counter-clockwise from the direction of increasing x. You "
                        "are also told which way straight out from your place points in those degrees, so you can "
                        "turn what you see into a pull.",
}

_TEXTS = {"original": _ORIGINAL, "reworded-a": _REWORDED_A, "reworded-b": _REWORDED_B, "goal-free": _GOAL_FREE}
#: Lines of the shared view that state the goal; dropped under ``goal-free``.
GOAL_LINE_PREFIXES = ("The nest is",)


def instructions(vision: str, wording: str) -> str:
    """
    Return the fixed instructions for a vision and a wording.

    Parameters
    ----------
    vision : str
        One of :data:`VISIONS`.
    wording : str
        One of :data:`WORDINGS`; ``pose`` exists in every wording that defines
        ``sense-pose`` (the original and goal-free ones).

    Returns
    -------
    str
        The instructions; ``original`` reproduces
        :func:`piano_movers.ant_brain.system_prompt` exactly for grip, load and board.
    """
    if vision not in VISIONS or wording not in _TEXTS:
        raise ValueError(f"unknown vision or wording: {vision!r}, {wording!r}")
    text = _TEXTS[wording]
    key = f"sense-{vision}"
    if key not in text:
        raise ValueError(f"wording {wording!r} has no {vision!r} vision")
    parts = [text["intro"], text["arena"], text["body"], text[key] + "\n" + text["bullets"]]
    if vision != "grip":
        parts.append(text["arena-directions"])
    parts += [text["directions"], text["answer"]]
    return "\n\n".join(parts)


def arena_view(board: Board, load: Load) -> dict[str, Any]:
    """
    Return the arena and load-shape parts of a board-vision view, as :meth:`World.view` builds them.

    Parameters
    ----------
    board, load : Board, Load
        The puzzle.

    Returns
    -------
    dict[str, Any]
        ``{"arena": ..., "load_shape": ...}``.
    """
    return {"arena": {"across_cm": board.breadth,
                      "walls": [{"at_x_cm": w, "thickness_cm": board.wall, "opening_from_y_cm": board.gap_low,
                                 "opening_to_y_cm": board.gap_high} for w in (board.slit1, board.slit2)],
                      "nest": "beyond the second wall, toward larger x"},
            "load_shape": {"bar_length_cm": load.length, "long_crossbar_cm": load.long_bar,
                           "short_crossbar_cm": load.short_bar, "thickness_cm": load.width, "front": "the short crossbar"}}


def message(sense: dict[str, Any], vision: str, wording: str, board: Board, load: Load,
            view_from: dict[str, Any] | None = None) -> str:
    """
    Return the turn message for a recorded moment, drawn as a vision would show it.

    Parameters
    ----------
    sense : dict[str, Any]
        The moment's recorded sense (``GripSense`` as a dict).
    vision : str
        One of :data:`VISIONS`; any vision but ``grip`` needs a view, from the
        moment itself or from ``view_from``.
    wording : str
        One of :data:`WORDINGS`; only ``goal-free`` changes the message (it drops
        the line saying where the nest is).
    board, load : Board, Load
        The puzzle, for the arena lines of a board view.
    view_from : dict or None
        Another moment's sense whose shared view replaces this moment's (the
        scrambled null); the ant's own grip, place and facing stay its own.

    Returns
    -------
    str
        The message.
    """
    known = {f.name for f in fields(GripSense)}
    own = {k: v for k, v in sense.items() if k in known}
    if vision == "grip":
        own.update(view=None, facing_world_deg=None, place=None)
        return turn_prompt(GripSense(**own))
    source = view_from if view_from is not None else sense
    if not source.get("view"):
        raise ValueError("this moment has no recorded view")
    view = copy.deepcopy(source["view"])
    view.pop("arena", None)
    view.pop("load_shape", None)
    if vision == "board":
        view.update(arena_view(board, load))
    own["view"] = view
    lines = turn_prompt(GripSense(**own)).split("\n")
    if vision == "pose":
        lines = [ln for ln in lines if not ln.startswith(("Ants holding the load:", "- ant at"))]
    if wording == "goal-free":
        lines = [ln for ln in lines if not ln.startswith(GOAL_LINE_PREFIXES)]
    return "\n".join(lines)


class Budget:
    """
    A spending limit shared by calls made at the same time.

    Before a call, its worst case is reserved; the call is refused if what has
    been spent plus every open reserve would pass the cap. After the call the
    reserve is released and the call's real cost is charged.

    Parameters
    ----------
    cap_usd : float
        The limit.
    spent_usd : float
        What was already spent toward it (for example by a smoke run).
    """

    def __init__(self, cap_usd: float, spent_usd: float = 0.0) -> None:
        self.cap_usd, self.spent_usd, self.held_usd = cap_usd, spent_usd, 0.0
        self._lock = threading.Lock()

    def reserve(self, worst_usd: float) -> bool:
        """Reserve a call's worst case; return False, reserving nothing, if that could pass the cap."""
        with self._lock:
            if self.spent_usd + self.held_usd + worst_usd > self.cap_usd:
                return False
            self.held_usd += worst_usd
            return True

    def settle(self, worst_usd: float, actual_usd: float) -> None:
        """Release a reserve and charge what the call really cost."""
        with self._lock:
            self.held_usd -= worst_usd
            self.spent_usd += actual_usd


class TurnLogs:
    """
    Colony runs' turn logs, each read from disk once and kept.

    Parameters
    ----------
    root : Path
        The folder holding one folder per run, each with a ``turns.jsonl``.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._runs: dict[str, dict[int, dict[str, Any]]] = {}

    def pair(self, run: str, turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Return a turn and the turn before it.

        Parameters
        ----------
        run : str
            The run folder's name.
        turn : int
            The turn wanted.

        Returns
        -------
        tuple[dict[str, Any], dict[str, Any]]
            Turn ``turn - 1`` and turn ``turn``, as recorded.
        """
        if run not in self._runs:
            lines = (self.root / run / "turns.jsonl").read_text().splitlines()
            self._runs[run] = {row["turn"]: row for row in (json.loads(x) for x in lines if x.strip())}
        rows = self._runs[run]
        return rows[turn - 1], rows[turn]
