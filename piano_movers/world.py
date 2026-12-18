"""
A load in the puzzle (or in open space) that outside decision-makers drive, one ant at a time.

The Gillespie colony (:mod:`piano_movers.ants`) decides for its ants by rule.
Here the decisions come from outside: a rule, or a language-model agent on a
Marcus board. Each holding ant is asked on its turn what it senses and
answers with an :class:`Action`; the world then runs the physics with every
ant's latest action.

What an ant senses (:class:`GripSense`) is exactly what the model ant of
Supplementary Note 1 senses, and nothing more:

- where on the load it holds, in words;
- the motion it feels at its grip: a direction, in degrees counter-clockwise
  from straight out of the load, and a speed;
- whether its place is close to a wall (it is then knocked off, as in the
  model, and the world reports it);
- during its first ``informed_seconds`` after grabbing on, which way the next
  gap in the walls is, in the same degrees.

It never senses a map, another ant, or any part of the load but its own grip.

The physics, the places on the load, the pulling limit of 52 degrees and the
knocking-off near walls are the colony's own, reused unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from piano_movers.ants import EMPTY, LIFTER, PULLER, Colony, Params, clip_to_normal, outline
from piano_movers.geometry import Board, Load

#: The outline's twelve edges (see :func:`piano_movers.ants.outline`), in words.
EDGE_WORDS = (
    "the end of the long crossbar (one tip)",
    "the inner face of the long crossbar, beside the bar",
    "one side of the long bar",
    "the inner face of the short crossbar, beside the bar",
    "the end of the short crossbar (one tip)",
    "the outer face of the short crossbar, at the front of the load",
    "the end of the short crossbar (the other tip)",
    "the inner face of the short crossbar, beside the bar (other side)",
    "the other side of the long bar",
    "the inner face of the long crossbar, beside the bar (other side)",
    "the end of the long crossbar (the other tip)",
    "the outer face of the long crossbar, at the back of the load",
)


def describe_site(load: Load, n: int, site: int) -> str:
    """
    Return where on the load a place is, in words.

    Parameters
    ----------
    load : Load
        The load.
    n : int
        The number of places on its outline.
    site : int
        The place.

    Returns
    -------
    str
        The edge of the T the place is on, as an ant holding it would know it.
    """
    corners = outline(load)
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    along = (site + 0.5) * lengths.sum() / n
    edge = int(np.searchsorted(np.cumsum(lengths), along, side="right"))
    return EDGE_WORDS[min(edge, len(EDGE_WORDS) - 1)]


@dataclass(frozen=True)
class Action:
    """
    What a holding ant does until its next turn.

    Attributes
    ----------
    kind : str
        ``"pull"``, ``"hold"`` (hold on without pulling) or ``"let_go"``.
    angle_deg : float
        For a pull, the direction in degrees counter-clockwise from straight
        out of the load; limited to plus or minus 52.
    why : str
        The ant's reason, as a model ant stated it; empty for a rule ant. It is
        recorded on the board and never changes what the world does, so two
        actions differing only in reason compare equal.
    """

    kind: str
    angle_deg: float = 0.0
    why: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if self.kind not in ("pull", "hold", "let_go"):
            raise ValueError(f"unknown action {self.kind!r}")


@dataclass(frozen=True)
class GripSense:
    """
    Everything an ant senses on its turn.

    Attributes
    ----------
    where : str
        Its place on the load, in words.
    felt_angle_deg : float
        The direction the load moves at its grip, degrees counter-clockwise
        from straight out of the load.
    felt_speed_mm_s : float
        How fast the load moves at its grip.
    felt_force_f0 : float
        How hard the load tugs at its grip, in units of one ant's pull: the
        local force signal of Eq. 2, gamma times the local velocity.
    near_wall : bool
        Whether its place is close enough to a wall to be crushed.
    exit_angle_deg : float or None
        While it still knows the way: the direction of the next gap in the
        walls, in the same degrees; otherwise ``None``.
    holding_seconds : float
        How long it has held on.
    pulling_angle_deg : float or None
        The angle it is pulling at, or ``None`` while it only holds.
    facing_world_deg : float or None
        With a wider view: which way "straight out" from its place points on
        the arena, degrees counter-clockwise from the nest's direction (+x).
    view : dict or None
        With a wider view: what every ant is shown this turn (:meth:`World.view`).
    place : int or None
        With a wider view: its own place, so it can find itself in the view.
    """

    where: str
    felt_angle_deg: float
    felt_speed_mm_s: float
    felt_force_f0: float
    near_wall: bool
    exit_angle_deg: float | None
    holding_seconds: float
    pulling_angle_deg: float | None
    facing_world_deg: float | None = None
    view: dict[str, Any] | None = None
    place: int | None = None


class World:
    """
    One load, its places, and the physics; the ants' decisions come from outside.

    Parameters
    ----------
    load : Load
        The load.
    params : Params
        The model's parameters (places, force, damping, pulling limit, wall gap).
    seed : int
        Seeds the physics' own randomness (none at present) and any rule driving it.
    board : Board or None
        The puzzle, or ``None`` for open space.
    start : tuple[float, float, float]
        The load's starting pose.
    informed_seconds : float
        How long a new ant knows the way: 1 / k_forget, about 11 s.
    """

    def __init__(self, load: Load, params: Params, seed: int, board: Board | None = None,
                 start: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 informed_seconds: float | None = None) -> None:
        self.colony = Colony(load, params, seed=seed, board=board, start=start)
        self.load, self.params, self.board = load, params, board
        self.informed_seconds = informed_seconds if informed_seconds is not None else 1.0 / params.k_forget
        self.holders: dict[int, str] = {}
        self.joined: dict[int, float] = {}

    # ----- places --------------------------------------------------------------------------------

    def empty_sites(self) -> list[int]:
        """Return the free places an ant may take: empty and not against a wall."""
        offsets, _, _, _ = self.colony._kinematics()
        near = self.colony._near_wall(offsets)
        return [i for i in range(self.params.n_max) if self.colony.role[i] == EMPTY and not near[i]]

    def holder(self, site: int) -> str | None:
        """Return the ant holding a place, or ``None``."""
        return self.holders.get(site)

    def attach(self, site: int, ant: str) -> None:
        """
        Put an ant on a free place; it holds on without pulling until it acts.

        Raises
        ------
        ValueError
            When the place is taken or against a wall.
        """
        if site not in self.empty_sites():
            raise ValueError(f"place {site} is not free")
        self.colony.role[site] = LIFTER
        self.colony.phi[site] = 0.0
        self.holders[site] = ant
        self.joined[site] = self.colony.t
        self.colony._set_damping()

    def act(self, site: int, action: Action) -> None:
        """Apply a holding ant's action until its next turn."""
        if site not in self.holders:
            raise ValueError(f"nobody holds place {site}")
        if action.kind == "let_go":
            self._release(site)
            return
        if action.kind == "hold":
            self.colony.role[site] = LIFTER
        else:
            self.colony.role[site] = PULLER
            self.colony.phi[site] = clip_to_normal(math.radians(action.angle_deg), self.params)
        self.colony._set_damping()

    def _release(self, site: int) -> None:
        """Empty a place."""
        self.colony.role[site] = EMPTY
        self.holders.pop(site, None)
        self.joined.pop(site, None)
        self.colony._set_damping()

    def pull_angle_deg(self, site: int) -> float:
        """Return the angle a place's ant is pulling at, degrees from straight out."""
        return math.degrees(float(self.colony.phi[site]))

    # ----- sensing -------------------------------------------------------------------------------

    def sense(self, site: int, vision: str = "grip") -> GripSense:
        """
        Return what the ant at a place senses now.

        Parameters
        ----------
        site : int
            The place.
        vision : str
            ``"grip"`` (only its own grip), ``"load"`` or ``"board"`` (also the
            shared view of :meth:`view`, and which way its place faces).
        """
        own = self._grip_sense(site)
        if vision == "grip":
            return own
        _, normals, _, _ = self.colony._kinematics()
        facing = math.degrees(math.atan2(normals[site][1], normals[site][0]))
        return replace(own, facing_world_deg=facing, view=self.view(vision), place=site)

    def view(self, vision: str) -> dict[str, Any] | None:
        """
        Return what every ant is shown this turn besides its own grip.

        Parameters
        ----------
        vision : str
            ``"grip"`` shows nothing more; ``"load"`` shows the load's
            position, angle and motion and every holding ant's place and pull;
            ``"board"`` adds the arena's walls, openings and the nest's side.

        Returns
        -------
        dict or None
            Geometry only, in centimetres and degrees counter-clockwise from
            the nest's direction (+x); it never names the puzzle's states.
        """
        if vision == "grip":
            return None
        if vision not in ("load", "board"):
            raise ValueError(f"unknown vision {vision!r}")
        x, y, theta = self.pose()
        v = np.array(self.colony.body.linearVelocity) / self.colony.scale
        offsets, _, _, angle = self.colony._kinematics()
        pulls = self.colony._pull_directions(angle)
        ants = []
        for site in sorted(self.holders):
            pulling = self.colony.role[site] == PULLER
            ants.append({"place": site, "where": describe_site(self.load, self.params.n_max, site),
                         "at_cm": [round(float(x + offsets[site][0]), 3), round(float(y + offsets[site][1]), 3)],
                         "pulling_toward_deg": round(math.degrees(math.atan2(pulls[site][1], pulls[site][0])), 1)
                         if pulling else None})
        view: dict[str, Any] = {
            "load": {"centre_cm": [round(x, 3), round(y, 3)],
                     "front_points_toward_deg": round(math.degrees(math.atan2(math.sin(theta), math.cos(theta))), 1),
                     "speed_mm_s": round(float(np.hypot(*v)) * 10, 2),
                     "moving_toward_deg": round(math.degrees(math.atan2(v[1], v[0])), 1) if np.any(v) else None,
                     "turning_deg_s": round(math.degrees(float(self.colony.body.angularVelocity)), 2)},
            "ants": ants,
        }
        if vision == "board" and self.board is not None:
            b = self.board
            view["arena"] = {"across_cm": b.breadth,
                             "walls": [{"at_x_cm": w, "thickness_cm": b.wall, "opening_from_y_cm": b.gap_low,
                                        "opening_to_y_cm": b.gap_high} for w in (b.slit1, b.slit2)],
                             "nest": "beyond the second wall, toward larger x"}
            view["load_shape"] = {"bar_length_cm": self.load.length, "long_crossbar_cm": self.load.long_bar,
                                  "short_crossbar_cm": self.load.short_bar, "thickness_cm": self.load.width,
                                  "front": "the short crossbar"}
        return view

    def _grip_sense(self, site: int) -> GripSense:
        """Return what the ant at a place feels at its own grip."""
        offsets, normals, velocities, _ = self.colony._kinematics()
        n, v = normals[site], velocities[site]
        speed = float(np.hypot(*v))
        felt = math.degrees(math.atan2(n[0] * v[1] - n[1] * v[0], n @ v)) if speed > 1e-9 else 0.0
        near = bool(self.colony._near_wall(offsets)[site])
        held = self.colony.t - self.joined.get(site, self.colony.t)
        exit_angle = None
        if held < self.informed_seconds:
            d = self.colony._target_direction(offsets[site])
            exit_angle = math.degrees(math.atan2(n[0] * d[1] - n[1] * d[0], n @ d))
        pulling = self.pull_angle_deg(site) if self.colony.role[site] == PULLER else None
        force = self.colony._gamma() * speed / self.params.f0
        return GripSense(describe_site(self.load, self.params.n_max, site), felt, speed * 10.0, force, near,
                         exit_angle, held, pulling)

    def pose(self) -> tuple[float, float, float]:
        """Return the load's centre of mass and angle."""
        return self.colony.pose()

    # ----- time ----------------------------------------------------------------------------------

    def advance(self, seconds: float) -> list[tuple[int, str]]:
        """
        Run the physics for a while with every ant's latest action.

        Returns
        -------
        list[tuple[int, str]]
            The places and ants knocked off against a wall meanwhile.
        """
        before = dict(self.holders)
        self.colony._advance(seconds)
        knocked = [(site, ant) for site, ant in before.items() if self.colony.role[site] == EMPTY]
        for site, _ in knocked:
            self.holders.pop(site, None)
            self.joined.pop(site, None)
        return knocked

    @property
    def t(self) -> float:
        """Return the simulated time in seconds."""
        return self.colony.t


__all__ = ["Action", "GripSense", "World", "describe_site"]
