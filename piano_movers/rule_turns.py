"""
The model ant's rules, played in turns through :class:`piano_movers.world.World`.

The Gillespie colony lets each ant act at its own random moment. An AI agent
can only act on turns. This plays the same rules on turns of fixed length, so
the effect of turns can be measured for free before any AI is involved:

- each free place gains an ant with probability 1 - exp(-k_on dt);
- a new ant knows the way for ``informed_seconds`` and pulls toward the next gap;
- after that, each turn it lets go with probability 1 - exp(-k_off dt);
  otherwise it pulls with the probability that Eq. 1's switching settles to,
  1 / (1 + exp(-2 p.f / F_ind)) (Eq. 14), and holds otherwise;
- a pulling ant turns to the motion it feels with probability
  1 - exp(-k_orient dt), as the model's reorientation events do.
"""

from __future__ import annotations

import math

import numpy as np

from piano_movers.ants import Params, puller_probability
from piano_movers.world import Action, GripSense, World


def rule_decide(sense: GripSense, p: Params, rng: np.random.Generator, dt: float) -> Action:
    """
    Return the model ant's choice for one turn, from what it senses and nothing else.

    Parameters
    ----------
    sense : GripSense
        What the ant senses at its grip.
    p : Params
        The model's rates and individuality parameter.
    rng : np.random.Generator
        The ant's random choices.
    dt : float
        The turn's length in seconds.

    Returns
    -------
    Action
        Pull toward the gap while it knows the way; otherwise let go, hold or
        pull as the model's rates and Eq. 14 give. A holding ant's pull is
        taken as straight out (it senses no other angle of its own).
    """
    if sense.exit_angle_deg is not None:
        return Action("pull", sense.exit_angle_deg)
    if rng.random() < 1 - math.exp(-p.k_off * dt):
        return Action("let_go")
    facing = sense.pulling_angle_deg if sense.pulling_angle_deg is not None else 0.0
    signal = sense.felt_force_f0 * p.f0 * math.cos(math.radians(sense.felt_angle_deg - facing))
    if sense.felt_speed_mm_s <= 0:
        signal = 0.0
    if rng.random() >= puller_probability(signal, p):
        return Action("hold")
    turn_now = sense.pulling_angle_deg is None or rng.random() < 1 - math.exp(-p.k_orient * dt)
    if turn_now and sense.felt_speed_mm_s > 0:
        return Action("pull", sense.felt_angle_deg)
    return Action("pull", facing)


class RuleTurns:
    """
    Drive a world's ants by the model's rules, one turn at a time.

    Parameters
    ----------
    world : World
        The world to drive.
    seed : int
        Seeds the rule's random choices.
    turn_seconds : float
        The length of a turn.
    """

    def __init__(self, world: World, seed: int, turn_seconds: float = 1.0) -> None:
        self.world, self.dt = world, turn_seconds
        self.rng = np.random.default_rng(seed)
        self.count = 0

    def decide(self, site: int) -> Action:
        """Return the rule's action for the ant at a place, from what it senses there only."""
        return rule_decide(self.world.sense(site), self.world.params, self.rng, self.dt)

    def turn(self) -> list[tuple[int, str]]:
        """
        Play one turn: arrivals, every holder's decision, then the physics for one turn.

        Returns
        -------
        list[tuple[int, str]]
            Ants knocked off against a wall during the turn.
        """
        p = self.world.params
        for site in self.world.empty_sites():
            if self.rng.random() < 1 - math.exp(-p.k_on * self.dt):
                self.count += 1
                self.world.attach(site, f"ant-{self.count}")
        for site in list(self.world.holders):
            self.world.act(site, self.decide(site))
        return self.world.advance(self.dt)


def dice_decide(sense: GripSense, p: Params, rng: np.random.Generator, dt: float) -> Action:
    """
    Return a pure-chance ant's choice for one turn: the baseline that knows nothing.

    It is the model ant's rule with both of its sources of information taken
    away. It is never told the way out, and it ignores the motion it feels, so
    whether it pulls is a coin toss (Eq. 14 with no force felt gives 1/2), and
    each pull points in a fresh direction drawn evenly from its reach.
    It still lets go at the model's rate, so the load carries as many ants as
    under the rule.

    Parameters
    ----------
    sense : GripSense
        What the ant senses at its grip; not used, apart from the type.
    p : Params
        The model's rates (k_off) and reach (phi_max).
    rng : np.random.Generator
        The ant's random choices.
    dt : float
        The turn's length in seconds.

    Returns
    -------
    Action
        Let go with probability 1 - exp(-k_off dt); otherwise hold or pull
        with even odds, a pull at an angle uniform in plus or minus phi_max.
    """
    if rng.random() < 1 - math.exp(-p.k_off * dt):
        return Action("let_go")
    if rng.random() < 0.5:
        return Action("hold")
    reach = math.degrees(p.phi_max)
    return Action("pull", float(rng.uniform(-reach, reach)))
