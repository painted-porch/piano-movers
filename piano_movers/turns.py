"""
Run a world and its ants through a board, one turn at a time.

Each turn, in order:

1. The world opens a grip card for each free place with probability
   1 - exp(-k_on dt), as ants arrive from the nest in the model.
2. Each agent not holding the load pulls a card if one is open.
3. The world posts, for every held place, what its grip feels (or that its ant
   was knocked off against a wall).
4. Each holding agent reads the felt mark of its own place, and nothing else,
   decides, and posts its action on its own place. An agent told it was
   knocked off closes its card instead.
5. The world reads the actions on the held places, applies them (an action
   from a new agent on a place means it has grabbed on), and runs the physics
   for one turn.

The runner keeps time and order, like a referee's clock; every fact an agent
or the world acts on comes off the board.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from piano_movers.board import AntBoard, Felt, Grip, Posted
from piano_movers.world import Action, GripSense, World

Decide = Callable[[str, GripSense], Action]
#: Asks a turn's holding agents together; ``None`` for an agent means no readable answer.
DecideBatch = Callable[[list[tuple[str, GripSense]]], list[Action | None]]


class TurnRunner:
    """
    One colony on one board.

    Parameters
    ----------
    world : World
        The load and its physics.
    board : AntBoard
        The shared board.
    agents : list[str]
        The agents available to carry; an idle one pulls a card when it can.
    decide : Decide
        Each agent's decision, from the sense it read off the board.
    seed : int
        Seeds the world's arrivals.
    turn_seconds : float
        The length of a turn.
    agent_boards : dict[str, AntBoard] or None
        A board per agent (each on its own session); by default every agent
        uses ``board``, which the world always uses.
    vision : str
        What every ant is shown besides its own grip: ``"grip"``, ``"load"``
        or ``"board"`` (:meth:`piano_movers.world.World.view`); the view
        travels inside each felt mark, so it adds no marks or reads.
    decide_batch : DecideBatch or None
        When given, a turn's holding agents are asked together through it (an
        AI colony asks them at the same time) instead of one by one through
        ``decide``. An agent answered with ``None`` posts no action, so its
        ant goes on doing what it was doing.
    """

    def __init__(self, world: World, board: AntBoard, agents: list[str], decide: Decide, seed: int,
                 turn_seconds: float = 1.0, agent_boards: dict[str, AntBoard] | None = None,
                 decide_batch: DecideBatch | None = None, vision: str = "grip") -> None:
        self.world, self.board, self.agents, self.decide = world, board, agents, decide
        self.agent_boards = agent_boards or {}
        self.decide_batch = decide_batch
        self.last_events: dict[str, list[int]] = {"arrived": [], "let_go": [], "knocked": []}
        self.vision = vision
        self.unanswered = 0
        self.dt = turn_seconds
        self.rng = np.random.default_rng(seed)
        self.grips: dict[str, Grip] = {}
        self.opened: set[int] = set()
        self.knocked: set[int] = set()
        self.turn_number = 0
        self.decisions = 0

    def _board(self, agent: str) -> AntBoard:
        """Return the board an agent uses."""
        return self.agent_boards.get(agent, self.board)

    def turn(self) -> None:
        """Play one turn (see the module's description)."""
        self.turn_number += 1
        w, p = self.world, self.world.params
        events: dict[str, list[int]] = {"arrived": [], "let_go": [], "knocked": []}
        for place in w.empty_sites():
            if place not in self.opened and self.rng.random() < 1 - math.exp(-p.k_on * self.dt):
                self.board.open_grip(place)
                self.opened.add(place)
        # Only as many idle agents ask as there are open cards: an ask that finds nothing
        # still costs the kernel a call and a log line (marcus #1028).
        idle = [a for a in self.agents if a not in self.grips]
        wanted = len(self.opened)
        start = self.turn_number % max(1, len(idle))
        for agent in (idle[start:] + idle[:start])[:wanted]:
            grip = self._board(agent).pull_grip(agent)
            if grip is not None:
                self.grips[agent] = grip
                self.opened.discard(grip.place)
                w.attach(grip.place, agent)
                events["arrived"].append(grip.place)
        for place in list(w.holders) + sorted(self.knocked):
            knocked = place in self.knocked
            sense = None if knocked else w.sense(place, self.vision)
            self.board.post_felt(place, Felt(self.turn_number, sense, knocked))
        self.knocked.clear()
        asks: list[tuple[str, GripSense]] = []
        for agent, grip in list(self.grips.items()):
            mine = self._board(agent)
            felt = mine.read_felt(agent, grip.place)
            if felt is None:
                continue
            if felt.knocked_off or felt.sense is None:
                mine.close_grip(agent, grip)
                del self.grips[agent]
                continue
            asks.append((agent, felt.sense))
        answers: list[Action | None]
        if self.decide_batch is not None:
            answers = self.decide_batch(asks) if asks else []
        else:
            answers = [self.decide(agent, sense) for agent, sense in asks]
        for (agent, _sense), action in zip(asks, answers, strict=True):
            self.decisions += 1
            if action is None:
                self.unanswered += 1
                continue
            grip = self.grips[agent]
            mine = self._board(agent)
            mine.post_action(agent, grip, Posted(agent, self.turn_number, action))
            if action.kind == "let_go":
                mine.close_grip(agent, grip)
                del self.grips[agent]
        posted = self.board.read_actions(sorted(w.holders))
        for place in list(w.holders):
            mark = posted.get(place)
            if mark is not None and mark.turn == self.turn_number and mark.agent == w.holders[place]:
                if mark.action.kind == "let_go":
                    events["let_go"].append(place)
                w.act(place, mark.action)
        for place, _agent in w.advance(self.dt):
            self.knocked.add(place)
            events["knocked"].append(place)
        self.last_events = events
