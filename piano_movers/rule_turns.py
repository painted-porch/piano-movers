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

from piano_movers.ants import puller_probability
from piano_movers.world import Action, World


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
        """Return the rule's action for the ant at a place."""
        p, w = self.world.params, self.world
        sense = w.sense(site)
        if sense.exit_angle_deg is not None:
            return Action("pull", sense.exit_angle_deg)
        if self.rng.random() < 1 - math.exp(-p.k_off * self.dt):
            return Action("let_go")
        _, _, velocities, angle = w.colony._kinematics()
        pull_dir = w.colony._pull_directions(angle)[site]
        signal = float(pull_dir @ (w.colony._gamma() * velocities[site]))
        if self.rng.random() >= puller_probability(signal, p):
            return Action("hold")
        current = sense.pulling_angle_deg
        turn_now = current is None or self.rng.random() < 1 - math.exp(-p.k_orient * self.dt)
        if turn_now and sense.felt_speed_mm_s > 0:
            return Action("pull", sense.felt_angle_deg)
        return Action("pull", current if current is not None else 0.0)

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
