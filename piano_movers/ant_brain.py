"""
An AI ant: a language model in place of the model ant's rule.

It is told only what a model ant senses (:class:`piano_movers.world.GripSense`)
and answers with one action for the next second. It is never told the maze's
layout, where the other ants are, or what they do; it cannot address them, and
nothing it says reaches anyone but the world, through the board.

The prompts are plain and fixed, so every agent in a run is told the same
thing; :data:`SYSTEM` is fingerprinted into each run's record.
"""

from __future__ import annotations

import re
from dataclasses import replace

from piano_movers.world import Action, GripSense

SYSTEM = """You are an ant. Together with other ants you are carrying a large, rigid, T-shaped piece of food back to your nest.

The food is in a walled arena. Between the food and the nest are two walls, each with one opening in its middle, and the food is wider than either opening is long, so it has to be turned and steered to get through.

You hold the food in your jaws at one place on its edge and stand outside it. You can pull the food toward yourself, in any direction up to 52 degrees either side of straight out from the food at your place. You can also hold on without pulling, or let go.

You cannot see, hear or talk to the other ants, and you cannot see the walls or the food as a whole. Each second you feel only this, at your own grip:
- which way the food is moving there, and how fast;
- how hard it tugs at you, measured in ant-pulls (one ant's full pull is 1);
- if you have just grabbed on: which way the next opening is. Ants that have just arrived know this for about 11 seconds and then forget it.

Directions are in degrees counter-clockwise from straight out from the food at your place, as seen from above: 0 is straight out, 52 is as far one way as you can pull, -52 as far the other way.

Each second, choose what to do for the next second. Think briefly, in at most two short sentences, then end your answer with one line in exactly one of these forms:
ACTION: PULL <degrees>
ACTION: HOLD
ACTION: LET GO"""

_GRIP_SENSING = ("You cannot see, hear or talk to the other ants, and you cannot see the walls or the food as a whole. "
                 "Each second you feel only this, at your own grip:")
_WIDER = {
    "load": ("You cannot hear or talk to the other ants, and you cannot see the walls. But each second you can see the "
             "food as a whole: where it is, which way it points and how it moves, and where every ant holding it is "
             "and which way each pulls. At your own grip you also feel:"),
    "board": ("You cannot hear or talk to the other ants. But each second you can see the whole arena from above: the "
              "walls and their openings, where the food is, which way it points and how it moves, and where every ant "
              "holding it is and which way each pulls. At your own grip you also feel:"),
}
_ARENA_DIRECTIONS = ("\n\nWhat you see is given in centimetres, with x increasing toward the nest and y across the "
                     "arena, and in degrees counter-clockwise from the nest's direction. You are also told which way "
                     "straight out from your place points in those degrees, so you can turn what you see into a pull.")


def system_prompt(vision: str = "grip") -> str:
    """
    Return the ant's fixed instructions for a vision setting.

    Parameters
    ----------
    vision : str
        ``"grip"`` returns :data:`SYSTEM` unchanged; ``"load"`` and ``"board"``
        change only the paragraph on what the ant perceives and add one on the
        arena's directions.

    Returns
    -------
    str
        The instructions.
    """
    if vision == "grip":
        return SYSTEM
    if vision not in _WIDER:
        raise ValueError(f"unknown vision {vision!r}")
    head, tail = SYSTEM.split("\n\nDirections are in degrees", 1)
    return head.replace(_GRIP_SENSING, _WIDER[vision]) + _ARENA_DIRECTIONS + "\n\nDirections are in degrees" + tail


def _view_lines(sense: GripSense) -> list[str]:
    """Return the shared view as lines of text, or nothing at the grip setting."""
    view = sense.view
    if not view:
        return []
    lines = []
    if sense.facing_world_deg is not None:
        lines.append(f"Straight out from your place points toward {sense.facing_world_deg:+.0f} degrees on the arena.")
    load = view["load"]
    moving = (f"moving toward {load['moving_toward_deg']:+.0f} degrees at {load['speed_mm_s']:.1f} mm per second"
              if load["moving_toward_deg"] is not None and load["speed_mm_s"] >= 0.05 else "not moving")
    lines.append(f"The load's centre is at x = {load['centre_cm'][0]:.2f} cm, y = {load['centre_cm'][1]:.2f} cm; "
                 f"its front (the short crossbar) points toward {load['front_points_toward_deg']:+.0f} degrees; "
                 f"it is {moving} and turning {load['turning_deg_s']:+.1f} degrees per second.")
    lines.append(f"Ants holding the load: {len(view['ants'])}.")
    for ant in view["ants"]:
        doing = (f"pulling toward {ant['pulling_toward_deg']:+.0f} degrees" if ant["pulling_toward_deg"] is not None
                 else "holding without pulling")
        you = " (you)" if ant["place"] == sense.place else ""
        lines.append(f"- ant at {ant['where']}{you} (x = {ant['at_cm'][0]:.2f}, y = {ant['at_cm'][1]:.2f}): {doing}")
    if "arena" in view:
        arena, shape = view["arena"], view["load_shape"]
        lines.append(f"The arena is {arena['across_cm']:.2f} cm across (y from 0 to {arena['across_cm']:.2f}).")
        for n, wall in enumerate(arena["walls"], start=1):
            lines.append(f"Wall {n} stands at x = {wall['at_x_cm']:.2f} cm ({wall['thickness_cm']:.2f} cm thick), "
                         f"with its opening from y = {wall['opening_from_y_cm']:.2f} to {wall['opening_to_y_cm']:.2f} cm.")
        lines.append(f"The nest is {arena['nest']}.")
        lines.append(f"The food is a bar {shape['bar_length_cm']:.2f} cm long and {shape['thickness_cm']:.2f} cm thick, "
                     f"with a crossbar {shape['long_crossbar_cm']:.2f} cm long at its back and one "
                     f"{shape['short_crossbar_cm']:.2f} cm long at its front.")
    return lines


_ACTION = re.compile(r"ACTION:\s*(PULL\s*([+-]?\d+(?:\.\d+)?)|HOLD|LET\s*GO)", re.IGNORECASE)


def turn_prompt(sense: GripSense) -> str:
    """
    Return what the ant is told on one turn.

    Parameters
    ----------
    sense : GripSense
        What it senses at its grip.

    Returns
    -------
    str
        Its place, how long it has held on, what it feels, what it is doing,
        and, while it still knows it, the way to the next opening.
    """
    lines = [f"You hold the food at {sense.where}. You have held on for {sense.holding_seconds:.0f} seconds."]
    if sense.felt_speed_mm_s < 0.05:
        lines.append("The food is not moving at your grip, and you feel no tug.")
    else:
        lines.append(f"At your grip the food is moving toward {sense.felt_angle_deg:+.0f} degrees at "
                     f"{sense.felt_speed_mm_s:.1f} mm per second, tugging at you with "
                     f"{sense.felt_force_f0:.1f} ant-pulls.")
    if sense.pulling_angle_deg is None:
        lines.append("You are holding on without pulling.")
    else:
        lines.append(f"You are pulling toward {sense.pulling_angle_deg:+.0f} degrees.")
    if sense.exit_angle_deg is not None:
        lines.append(f"You know the way: the next opening is toward {sense.exit_angle_deg:+.0f} degrees.")
    else:
        lines.append("You no longer remember which way the opening is.")
    lines.extend(_view_lines(sense))
    lines.append("What do you do for the next second?")
    return "\n".join(lines)


#: The most of an answer's reason kept on the board, in characters; a longer reason is cut with an ellipsis.
REASON_LIMIT = 600


def answer_reason(text: str) -> str:
    """
    Return the reason in a model's answer: everything before its last ``ACTION:`` line, on one line.

    Parameters
    ----------
    text : str
        The model's answer.

    Returns
    -------
    str
        The reason, whitespace collapsed and cut to :data:`REASON_LIMIT` characters; empty when the answer
        gives none.
    """
    matches = list(_ACTION.finditer(text))
    before = text[: matches[-1].start()] if matches else text
    reason = " ".join(before.split())
    return reason if len(reason) <= REASON_LIMIT else reason[: REASON_LIMIT - 1].rstrip() + "…"


def action_with_reason(text: str) -> Action | None:
    """Return the action an answer chose, carrying the answer's reason, or ``None`` if it named none."""
    action = parse_action(text)
    return None if action is None else replace(action, why=answer_reason(text))


def parse_action(text: str) -> Action | None:
    """
    Return the action an answer chose, or ``None`` if it named none.

    Parameters
    ----------
    text : str
        The model's answer.

    Returns
    -------
    Action or None
        The last ``ACTION:`` line's choice; pull angles are passed on as given
        (the world limits them to 52 degrees).
    """
    found = _ACTION.findall(text)
    if not found:
        return None
    whole, angle = found[-1]
    word = whole.upper()
    if word.startswith("PULL"):
        return Action("pull", float(angle))
    if word.startswith("HOLD"):
        return Action("hold")
    return Action("let_go")
