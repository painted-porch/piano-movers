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
    lines.append("What do you do for the next second?")
    return "\n".join(lines)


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
