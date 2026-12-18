"""
The board the ants and the world share: grip cards, what each grip feels, and what each ant does.

Nothing passes between an ant and another ant, or between an ant and the world,
except through these marks:

- **Grip cards.** One open card stands for one free place on the load. An ant
  that wants to carry pulls a card (``request_next_task``); the card names its
  place. Letting go, or being knocked off, closes the card. The world opens a
  card for a free place at the model's arrival rate, as ants arrive from the
  nest in the model.
- **Felt marks** (subject ``felt.<place>``), posted by the world each turn for
  every held place: exactly what a model ant senses there
  (:class:`piano_movers.world.GripSense`), plus whether its ant was knocked off.
- **Action marks** (subject ``act.<place>``), posted by the ant holding that
  place on its grip card: pull at an angle, hold, or let go.

:class:`MemoryBoard` keeps these in memory for tests and free runs;
:class:`MarcusBoard` keeps them on a Marcus kernel through contract tools only
(marcus-toolkit's MCP client), as the termite extension does.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from piano_movers.world import Action, GripSense

GRIP_TYPE = "grip"
GRIP_REGISTRATION: dict[str, dict[str, Any]] = {
    GRIP_TYPE: {"evidence_schema": {"type": "object", "required": ["place"]}, "requires_source_tree": False}
}


@dataclass(frozen=True)
class Grip:
    """A grip card an ant holds: which card, which place, and the lease the kernel issued."""

    card_id: str
    place: int
    lease_epoch: int | None = None


@dataclass(frozen=True)
class Felt:
    """A felt mark: the turn it was posted for, what the grip senses, and whether its ant was knocked off."""

    turn: int
    sense: GripSense | None
    knocked_off: bool = False


@dataclass(frozen=True)
class Posted:
    """An action mark: who posted it, on which turn, and the action."""

    agent: str
    turn: int
    action: Action


class AntBoard(Protocol):
    """What the ants and the world can do on the board."""

    def open_grip(self, place: int) -> None: ...
    def pull_grip(self, agent: str) -> Grip | None: ...
    def post_felt(self, place: int, felt: Felt) -> None: ...
    def read_felt(self, agent: str, place: int) -> Felt | None: ...
    def post_action(self, agent: str, grip: Grip, posted: Posted) -> None: ...
    def read_actions(self, places: list[int]) -> dict[int, Posted]: ...
    def close_grip(self, agent: str, grip: Grip) -> None: ...


#: Marks start with a word, so the text is not bare JSON: the kernel's tool layer parses any
#: argument that looks like JSON into an object and then refuses it as not a string.
FELT_PREFIX, ACT_PREFIX = "felt ", "act "


def encode_felt(felt: Felt) -> str:
    """Return a felt mark as the text a board stores."""
    return FELT_PREFIX + json.dumps({"turn": felt.turn, "knocked_off": felt.knocked_off,
                       "sense": asdict(felt.sense) if felt.sense is not None else None})


def decode_felt(text: str) -> Felt:
    """Return a felt mark from its stored text."""
    data = json.loads(text.removeprefix(FELT_PREFIX))
    sense = GripSense(**data["sense"]) if data.get("sense") else None
    return Felt(int(data["turn"]), sense, bool(data.get("knocked_off")))


def encode_posted(posted: Posted) -> str:
    """Return an action mark as the text a board stores, with the ant's reason when it gave one."""
    data: dict[str, Any] = {"agent": posted.agent, "turn": posted.turn, "kind": posted.action.kind,
                            "angle_deg": posted.action.angle_deg}
    if posted.action.why:
        data["why"] = posted.action.why
    return ACT_PREFIX + json.dumps(data)


def decode_posted(text: str) -> Posted:
    """Return an action mark from its stored text."""
    data = json.loads(text.removeprefix(ACT_PREFIX))
    return Posted(str(data["agent"]), int(data["turn"]),
                  Action(str(data["kind"]), float(data["angle_deg"]), why=str(data.get("why") or "")))


class MemoryBoard:
    """The board kept in memory, for unit tests and free runs."""

    def __init__(self) -> None:
        self.open: list[int] = []
        self.held: dict[str, Grip] = {}
        self.felt: dict[int, str] = {}
        self.actions: dict[int, str] = {}
        self.cards = 0
        self.calls = 0

    def open_grip(self, place: int) -> None:
        """Open a card for a free place."""
        self.calls += 1
        if place not in self.open:
            self.open.append(place)

    def pull_grip(self, agent: str) -> Grip | None:
        """Give an ant the oldest open card, or nothing."""
        self.calls += 1
        if not self.open:
            return None
        self.cards += 1
        grip = Grip(f"grip-{self.cards}", self.open.pop(0))
        self.held[agent] = grip
        return grip

    def post_felt(self, place: int, felt: Felt) -> None:
        """Post what a place's grip feels."""
        self.calls += 1
        self.felt[place] = encode_felt(felt)

    def read_felt(self, agent: str, place: int) -> Felt | None:
        """Read the newest felt mark on a place."""
        self.calls += 1
        text = self.felt.get(place)
        return decode_felt(text) if text is not None else None

    def post_action(self, agent: str, grip: Grip, posted: Posted) -> None:
        """Post an ant's action on its place."""
        self.calls += 1
        self.actions[grip.place] = encode_posted(posted)

    def read_actions(self, places: list[int]) -> dict[int, Posted]:
        """Read the newest action on each of the given places."""
        self.calls += 1
        return {p: decode_posted(self.actions[p]) for p in places if p in self.actions}

    def close_grip(self, agent: str, grip: Grip) -> None:
        """Close an ant's grip card."""
        self.calls += 1
        self.held.pop(agent, None)


class ToolClient(Protocol):
    """An MCP client with ``call_tool``, as marcus-toolkit provides."""

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | None: ...


class BoardError(RuntimeError):
    """The kernel refused a board call or gave no readable reply."""


class MarcusBoard:
    """
    The board on a Marcus kernel, through contract tools only.

    Parameters
    ----------
    client : ToolClient
        A connected MCP client; one per agent so each has its own session.
    project_id : str
        The project's registry id.
    world_id : str
        The agent id the world posts felt marks and opens cards under.
    log : Callable or None
        Receives one record per call: tool, milliseconds, ok.
    progress_why : bool
        Send each action's reason as ``why`` on ``report_task_progress``, so the kernel stores it as the marker's
        reason. Only a kernel with contract 2.3.0 or later takes that argument (issue #1109); the reason is in
        the mark's own text either way.
    """

    def __init__(self, client: ToolClient, project_id: str, world_id: str = "world",
                 log: Callable[[dict[str, Any]], None] | None = None, progress_why: bool = False) -> None:
        self.client, self.project_id, self.world_id, self.log = client, project_id, world_id, log
        self.progress_why = progress_why
        self.opened = 0

    def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        begun = time.perf_counter()
        reply = self.client.call_tool(tool, args)
        if self.log is not None:
            self.log({"at": round(time.time(), 3), "tool": tool,
                      "ms": round((time.perf_counter() - begun) * 1000, 1),
                      "ok": reply is not None and reply.get("success") is not False})
        if reply is None:
            raise BoardError(f"{tool}: no readable reply ({getattr(self.client, 'last_error', '')})")
        return reply

    def register(self, agent: str, role: str = "ant") -> None:
        """Register an agent with the project; the kernel offers work to no one else."""
        reply = self._call("register_agent", {"agent_id": agent, "name": agent, "role": role,
                                              "skills": ["carry"], "project_id": self.project_id})
        if reply.get("success") is not True:
            raise BoardError(f"register_agent refused {agent}: {reply}")

    def open_grip(self, place: int) -> None:
        """Add a grip card for a free place; every card gets its own number, since names must differ."""
        self.opened += 1
        spec = {"name": f"Grip {self.opened}: hold the load at place {place}",
                "description": f"Hold the load at place {place} and carry it.",
                "task_type": GRIP_TYPE, "inputs": {"place": place}}
        reply = self._call("create_tasks", {"task_description": spec["description"], "project_id": self.project_id,
                                            "options": {"path": "direct", "tasks": [spec]}})
        if reply.get("success") is not True:
            raise BoardError(f"create_tasks refused a grip for place {place}: {reply}")

    def pull_grip(self, agent: str) -> Grip | None:
        """Ask the kernel for a grip card."""
        reply = self._call("request_next_task", {"agent_id": agent})
        task = reply.get("task")
        if reply.get("success") is True and isinstance(task, dict):
            place = (task.get("inputs") or {}).get("place")
            if not isinstance(place, int):
                raise BoardError(f"grip card {task.get('id')} names no place: {task}")
            return Grip(str(task["id"]), place, reply.get("lease_epoch"))
        return None

    def post_felt(self, place: int, felt: Felt) -> None:
        """Post what a place's grip feels, as the world's opinion on that place."""
        self._call("give_opinion", {"agent_id": self.world_id, "subject": f"felt.{place}",
                                    "what": encode_felt(felt)})

    def _newest(self, subject: str) -> str | None:
        reply = self._call("query_project_history", {"project_id": self.project_id, "query_type": "opinions",
                                                     "subject": subject, "limit": 1})
        if reply.get("success") is not True:
            raise BoardError(f"read of {subject} refused: {reply}")
        for entry in reply.get("data") or []:
            rows = entry.get("opinions") or []
            if rows:
                newest = max(rows, key=lambda r: str(r.get("timestamp") or ""))
                return str(newest.get("what") or newest.get("observation") or "")
        return None

    def read_felt(self, agent: str, place: int) -> Felt | None:
        """Read the newest felt mark on a place."""
        text = self._newest(f"felt.{place}")
        return decode_felt(text) if text else None

    def post_action(self, agent: str, grip: Grip, posted: Posted) -> None:
        """Post an ant's action as a progress report on its grip card, marked on its place."""
        args: dict[str, Any] = {"agent_id": agent, "task_id": grip.card_id, "status": "in_progress",
                                "progress": 50, "message": f"{posted.action.kind} at place {grip.place}",
                                "subject": f"act.{grip.place}", "observation": encode_posted(posted)}
        if grip.lease_epoch is not None:
            args["lease_epoch"] = grip.lease_epoch
        if self.progress_why and posted.action.why:
            args["why"] = posted.action.why
        self._call("report_task_progress", args)

    def read_actions(self, places: list[int]) -> dict[int, Posted]:
        """Read the newest action on each of the given places."""
        out = {}
        for place in places:
            text = self._newest(f"act.{place}")
            if text:
                out[place] = decode_posted(text)
        return out

    def close_grip(self, agent: str, grip: Grip) -> None:
        """Close an ant's grip card: it has let go, or been knocked off."""
        args: dict[str, Any] = {"agent_id": agent, "task_id": grip.card_id, "status": "completed",
                                "progress": 100, "message": f"Let go of place {grip.place}.",
                                "evidence": {"place": grip.place}}
        if grip.lease_epoch is not None:
            args["lease_epoch"] = grip.lease_epoch
        self._call("report_task_progress", args)
