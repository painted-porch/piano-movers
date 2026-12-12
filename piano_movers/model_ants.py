"""
AI ants: a turn's holding agents asked through a language model, at the same time, under a spending cap.

Each agent is asked with the fixed instructions of :mod:`piano_movers.ant_brain`
and told only what its own grip senses. Before a turn's calls are made, each
reserves its worst case (the prompt's characters taken as tokens at two
characters a token, plus the full output allowance); if the reserves would pass
the cap, no call is made and :class:`BudgetSpent` stops the run. Afterwards
each call is charged what its usage says it cost. Every call is written to the
record: who, what it was told, its answer, the action read, tokens, dollars and
time.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from piano_movers.ant_brain import parse_action, system_prompt, turn_prompt
from piano_movers.robust_probe import instructions
from piano_movers.world import Action, GripSense


class BudgetSpent(RuntimeError):
    """The next calls could take spending past the cap; the run must stop."""


MODELS: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-fable-5-2": (8.0, 40.0),
}
"""Dollars per million input and output tokens, for prompts of 100K tokens or fewer."""

_THINKING_OFF: dict[str, dict[str, str]] = {"claude-sonnet-5-5": {"type": "between_tools"}}


def thinking_off(model: str) -> dict[str, str]:
    """
    Return the thinking setting that makes a model answer without thinking first.

    Parameters
    ----------
    model : str
        The model's id.

    Returns
    -------
    dict[str, str]
        ``{"type": "between_tools"}`` for Sonnet 5.5, whose API refuses
        ``{"type": "disabled"}`` and thinks only between tool calls under this
        setting (these ants use no tools); ``{"type": "disabled"}`` for any
        other model, which Haiku 5.5 accepts at its default effort (medium).
    """
    return dict(_THINKING_OFF.get(model, {"type": "disabled"}))


COLONY_WORDINGS = ("original", "reworded-a", "reworded-b")
"""Instruction wordings a colony can run with; goal-free is left out because it also changes board messages."""

MEMORY_HEADING = "What you remember from the last seconds, oldest first:"
"""The heading of an agent's memory in its message (see :class:`ModelAnts`)."""

THINKING = ("default", "disabled", "high")
"""The thinking settings a run can ask for (see :class:`ModelAnts`)."""


class ModelAnts:
    """
    Ask holding agents through a model.

    Parameters
    ----------
    client : Any
        A provider client with ``messages.create`` (``anthropic.Anthropic``).
    model : str
        The model to ask.
    price : tuple[float, float]
        Dollars per million input and output tokens.
    max_tokens : int
        The output allowance of one call.
    cap_usd : float
        The run's spending limit.
    record : Path
        Where every call is written, one JSON line each.
    vision : str
        The vision setting, which picks the instructions (:func:`system_prompt`).
    wording : str
        ``"original"`` (the step 7 instructions) or a reworded set of the same
        content (``"reworded-a"``, ``"reworded-b"``, :mod:`piano_movers.robust_probe`);
        the turn messages are the same under every allowed wording.
    thinking : str
        ``"default"`` sends no thinking setting, so the model does as shipped;
        ``"disabled"`` asks it to answer without thinking first, with the
        setting :func:`thinking_off` names for the model; ``"high"`` leaves
        adaptive thinking on (Haiku 5.5's default) and asks for high effort
        (``output_config={"effort": "high"}``).
    memory_seconds : int
        How many of its own last seconds an agent is shown, each with what it
        was told and what it answered; 0, the default and the counted runs'
        setting, shows none. The memory is kept for each agent alone and never
        goes on the board.
    """

    def __init__(self, client: Any, model: str, price: tuple[float, float], max_tokens: int, cap_usd: float,
                 record: Path, vision: str = "grip", thinking: str = "default", wording: str = "original",
                 memory_seconds: int = 0) -> None:
        if thinking not in THINKING:
            raise ValueError(f"thinking must be one of {THINKING}, not {thinking!r}")
        self.thinking = thinking
        self.client, self.model, self.price, self.max_tokens = client, model, price, max_tokens
        self.cap_usd, self.record = cap_usd, record
        if wording not in COLONY_WORDINGS:
            raise ValueError(f"wording must be one of {COLONY_WORDINGS}, not {wording!r}")
        self.wording = wording
        self.system = system_prompt(vision) if wording == "original" else instructions(vision, wording)
        self.spent = 0.0
        self.calls = 0
        self.turn = 0
        if memory_seconds < 0:
            raise ValueError("memory_seconds must be 0 or more")
        self.memory_seconds = memory_seconds
        self.memories: dict[str, list[tuple[int, str, str]]] = {}
        self._lock = threading.Lock()

    def worst(self, prompt: str) -> float:
        """Return the most one call with this prompt can cost."""
        return ((len(self.system) + len(prompt)) / 2 * self.price[0] + self.max_tokens * self.price[1]) / 1e6

    def decide_batch(self, asks: list[tuple[str, GripSense]]) -> list[Action | None]:
        """
        Ask every agent of a turn at once and return their actions.

        Raises
        ------
        BudgetSpent
            When the turn's worst case would pass the cap; no call is made.
        """
        self.turn += 1
        prompts = [self.message(agent, turn_prompt(sense)) for agent, sense in asks]
        reserve = sum(self.worst(p) for p in prompts)
        if self.spent + reserve > self.cap_usd:
            raise BudgetSpent(f"${self.spent:.4f} spent; the next {len(asks)} calls could cost ${reserve:.4f}")
        with ThreadPoolExecutor(max_workers=max(1, len(asks))) as pool:
            return list(pool.map(self._ask, asks, prompts))

    def message(self, agent: str, now: str) -> str:
        """
        Return what an agent is sent this second: its memory, if any, then the present.

        Parameters
        ----------
        agent : str
            The agent.
        now : str
            The turn message for this second.

        Returns
        -------
        str
            ``now`` alone without memory, or with nothing yet remembered.
        """
        kept = [m for m in self.memories.get(agent, []) if self.turn - m[0] <= self.memory_seconds]
        self.memories[agent] = kept
        if not kept:
            return now
        past = "\n\n".join(f"{self.turn - t} second{'s' if self.turn - t != 1 else ''} ago you were told:\n{told}\n"
                             f"You answered: {answer}" for t, told, answer in kept)
        return f"{MEMORY_HEADING}\n\n{past}\n\nNow, this second:\n{now}"

    def _remember(self, agent: str, now: str, answer: str) -> None:
        """Keep this second's turn message and answer for the agent's later seconds."""
        if self.memory_seconds <= 0:
            return
        with self._lock:
            self.memories.setdefault(agent, []).append((self.turn, now, answer or "(no answer)"))

    def _ask(self, ask: tuple[str, GripSense], prompt: str) -> Action | None:
        """Ask one agent; record the call; return its action or ``None``."""
        agent, sense = ask
        begun = time.perf_counter()
        row: dict[str, Any] = {"turn": self.turn, "agent": agent, "model": self.model, "sense": asdict(sense),
                               "prompt": prompt}
        try:
            request: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens, "system": self.system,
                                       "messages": [{"role": "user", "content": prompt}]}
            if self.thinking == "disabled":
                request["thinking"] = thinking_off(self.model)
            elif self.thinking == "high":
                request["output_config"] = {"effort": "high"}
            reply = self.client.messages.create(**request)
        except Exception as error:  # noqa: BLE001 - a failed call is a turn with no answer, charged its worst case
            with self._lock:
                self.spent += self.worst(prompt)
                self.calls += 1
            row.update(ok=False, error=str(error), usd=self.worst(prompt))
            self._write(row)
            self._remember(agent, turn_prompt(sense), "")
            return None
        text = "".join(str(getattr(b, "text", "")) for b in reply.content if getattr(b, "type", "") == "text")
        tin, tout = int(reply.usage.input_tokens), int(reply.usage.output_tokens)
        usd = (tin * self.price[0] + tout * self.price[1]) / 1e6
        action = parse_action(text)
        with self._lock:
            self.spent += usd
            self.calls += 1
        row.update(ok=True, thinking_blocks=sum(getattr(b, "type", "") == "thinking" for b in reply.content),
                   answer=text.strip(), action=None if action is None else [action.kind, action.angle_deg],
                   input_tokens=tin, output_tokens=tout, usd=usd, stop_reason=getattr(reply, "stop_reason", None),
                   ms=round((time.perf_counter() - begun) * 1000, 1))
        self._write(row)
        self._remember(agent, turn_prompt(sense), text.strip())
        return action

    def _write(self, row: dict[str, Any]) -> None:
        """Append one call to the record."""
        with self._lock, self.record.open("a") as sink:
            sink.write(json.dumps(row) + "\n")
