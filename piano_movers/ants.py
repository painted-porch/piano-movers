"""
The ant model of Dreyer et al. (PNAS, December 2024), Supplementary Note 1, rebuilt from its text.

Ants hold the load at fixed sites spaced about 3 mm apart around its outline.
Each holder is in one of three roles:

- an informed puller: it has just joined, knows the way (the target), and pulls
  toward it;
- an uninformed puller: it has forgotten the way and pulls along the motion it
  feels at its own site;
- a lifter: it holds on without pulling.

What happens next is chosen by the Gillespie algorithm from five kinds of
event, each with a published rate (Table S5): an ant attaches to an empty site
(as an informed puller), an informed puller forgets, an uninformed ant switches
between pulling and lifting (more likely to pull when its pull agrees with the
motion it feels, Eq. 1), an uninformed ant lets go, or a puller turns to its
wanted direction. Between events the load moves under the pullers' forces in
the Box2D physics engine, heavily damped (Eq. 3).

Everything an uninformed ant senses is the load's motion at its own site,
``f_loc = gamma * v_loc`` (Eq. 2). That is the only thing coupling the ants.

Readings of the text that are this module's own (recorded as deviations):

- A lifter keeps the angle it last pulled at; that angle is its ``p`` in Eq. 1.
- An uninformed ant chosen to switch roles is drawn in proportion to its own
  rate (the Gillespie rule for Eq. 6); the text says "chosen at random".
- Table S5 gives the damping per carrier as 1.48 f0 s/cm and 1.44 f0 s; both
  are used as Box2D damping rates times the load's mass, with f0 = 2.8.
- Physics runs in units where the large load is in centimetres and the small
  load in millimetres, so both sit in the size range Box2D is built for; forces
  are scaled with lengths so the motion in centimetres is unchanged.
- The physics time step is at most 0.005 s and the load's mass is set so the
  load settles to its pulled speed within 0.1 s when every site is taken (the
  paper gives neither). Only damping times mass is published; the mass matters
  because this Box2D build damps as v (1 - c dt), which sets the speed to zero
  whenever c dt reaches 1; each step sets c' = c / (1 + c dt), which makes that
  the implicit form v / (1 + c dt) with the right steady speed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import Box2D
import numpy as np
from numpy.typing import NDArray

from piano_movers.geometry import Board, Load

EMPTY, INFORMED, PULLER, LIFTER = 0, 1, 2, 3


@dataclass(frozen=True)
class Params:
    """
    The model's parameters, Supplementary Table S5.

    Attributes
    ----------
    n_max : int
        Attachment sites on the load (15 small, 120 large).
    k_on, k_forget, k_c, k_off, k_orient : float
        Rates per second: attachment per empty site, forgetting per informed
        ant, basal role switching, detachment per uninformed ant, and
        reorientation per puller.
    f0 : float
        One puller's force.
    f_ind : float
        The individuality parameter, in the same force units (10 f0).
    gamma_lin, gamma_rot : float
        Damping per carrier, in units of f0 (times s/cm and s).
    phi_max : float
        The largest angle between a pull and the site's outward normal, radians.
    wall_gap : float
        Ants closer than this to a wall let go, in cm (0.5 mm).
    """

    n_max: int
    k_on: float = 0.015
    k_forget: float = 0.09
    k_c: float = 1.0
    k_off: float = 0.015
    k_orient: float = 0.7
    f0: float = 2.8
    f_ind: float = 28.0
    gamma_lin: float = 1.48
    gamma_rot: float = 1.44
    phi_max: float = math.radians(52)
    wall_gap: float = 0.05


SMALL = Params(n_max=15)
LARGE = Params(n_max=120)


def equilibrium_carriers(p: Params) -> float:
    """
    Return the long-run average number of ants on the load in open space (Eq. 12).

    Parameters
    ----------
    p : Params
        The model's parameters.

    Returns
    -------
    float
        n_max / (1 + k_off k_forget / (k_on (k_off + k_forget))).
    """
    return p.n_max / (1 + p.k_off * p.k_forget / (p.k_on * (p.k_off + p.k_forget)))


def damping_carriers(p: Params, carriers: int) -> int:
    """
    Return the number of carriers that sets the damping (Eq. 3).

    Parameters
    ----------
    p : Params
        The model's parameters.
    carriers : int
        Ants on the load.

    Returns
    -------
    int
        ``n_max`` while carriers are at most a fifth of the sites (the load is
        not yet lifted and drags on the ground), otherwise the carriers.
    """
    return p.n_max if carriers <= p.n_max / 5 else carriers


def puller_probability(signal: float, p: Params) -> float:
    """
    Return the chance that an ant that has just forgotten the way becomes a puller (Eq. 14).

    Parameters
    ----------
    signal : float
        ``p_i . f_loc``: how much its pull agrees with the force it feels.
    p : Params
        The model's parameters.

    Returns
    -------
    float
        1 / (1 + exp(-2 signal / f_ind)).
    """
    return 1.0 / (1.0 + math.exp(-2.0 * signal / p.f_ind))


def clip_to_normal(angle: float, p: Params) -> float:
    """
    Return a wanted pulling angle, relative to the site's outward normal, limited to +-phi_max.

    Parameters
    ----------
    angle : float
        The wanted angle from the normal, radians, any value.
    p : Params
        The model's parameters.

    Returns
    -------
    float
        The angle wrapped into (-pi, pi] and clipped to [-phi_max, phi_max].
    """
    wrapped = math.atan2(math.sin(angle), math.cos(angle))
    return max(-p.phi_max, min(p.phi_max, wrapped))


def order_parameter(directions: NDArray[np.float64], velocities: NDArray[np.float64]) -> float:
    """
    Return how aligned the pullers are with the motion at their sites (main text, Eq. 1).

    Parameters
    ----------
    directions : NDArray[np.float64]
        Unit pulling directions of the pullers, one row each.
    velocities : NDArray[np.float64]
        The load's velocity at each puller's site.

    Returns
    -------
    float
        The mean of p_i . v_loc_i / |v_loc_i| over pullers, or NaN with no
        pullers. 1 means every puller pulls exactly along the local motion.
    """
    if len(directions) == 0:
        return float("nan")
    speed = np.linalg.norm(velocities, axis=1)
    moving = speed > 0
    if not moving.any():
        return float("nan")
    dots = np.einsum("ij,ij->i", directions[moving], velocities[moving]) / speed[moving]
    return float(dots.sum() / len(directions))


def outline(load: Load) -> NDArray[np.float64]:
    """
    Return the load's outline, counter-clockwise, in the body frame (centre of mass at the origin).

    Parameters
    ----------
    load : Load
        The load.

    Returns
    -------
    NDArray[np.float64]
        The 12 corners of the T's outline.
    """
    half, w, t = load.length / 2, load.width, load.width / 2
    lb, sb = load.long_bar / 2, load.short_bar / 2
    corners = np.array([[-half, -lb], [-half + w, -lb], [-half + w, -t], [half - w, -t], [half - w, -sb],
                        [half, -sb], [half, sb], [half - w, sb], [half - w, t], [-half + w, t],
                        [-half + w, lb], [-half, lb]])
    corners[:, 0] -= load.centroid_offset()
    return corners


def sites_on_outline(load: Load, n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Place n attachment sites evenly along the load's outline.

    Parameters
    ----------
    load : Load
        The load.
    n : int
        The number of sites.

    Returns
    -------
    tuple[NDArray, NDArray]
        Site positions and outward unit normals in the body frame, n rows each.
    """
    corners = outline(load)
    ends = np.roll(corners, -1, axis=0)
    edges = ends - corners
    lengths = np.linalg.norm(edges, axis=1)
    start = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    along = (np.arange(n) + 0.5) * lengths.sum() / n
    which = np.searchsorted(start, along, side="right") - 1
    fraction = (along - start[which]) / lengths[which]
    positions = corners[which] + edges[which] * fraction[:, None]
    unit = edges[which] / lengths[which][:, None]
    normals = np.column_stack([unit[:, 1], -unit[:, 0]])
    return positions, normals


def _rotate(vectors: NDArray[np.float64], angle: float | NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotate row vectors by an angle (or by one angle per row)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack([c * vectors[:, 0] - s * vectors[:, 1], s * vectors[:, 0] + c * vectors[:, 1]])


@dataclass
class Trace:
    """
    What a run records, sampled at fixed intervals.

    Attributes
    ----------
    rows : list[tuple[float, ...]]
        One row per sample: time (s), x, y (cm), theta (rad), vx, vy (cm/s),
        omega (rad/s), carriers, informed, pullers, order parameter.
    """

    rows: list[tuple[float, ...]] = field(default_factory=list)

    COLUMNS = ("t", "x", "y", "theta", "vx", "vy", "omega", "carriers", "informed", "pullers", "order")

    def array(self) -> NDArray[np.float64]:
        """Return the samples as an array, one column per name in ``COLUMNS``."""
        return np.array(self.rows, dtype=np.float64).reshape(-1, len(self.COLUMNS))


class Colony:
    """
    Ants carrying one load, in open space or in a puzzle.

    Parameters
    ----------
    load : Load
        The load.
    params : Params
        The model's parameters.
    seed : int
        The random seed; the same seed gives the same run.
    board : Board or None
        The puzzle, or ``None`` for open space.
    start : tuple[float, float, float]
        The load's starting pose (x, y, theta) in cm and radians.
    target : tuple[float, float]
        In open space, the direction informed ants pull toward.
    max_step : float
        The longest physics step, in seconds.
    relax : float
        Seconds for the load to settle to its pulled speed with every site
        taken; sets the load's mass, which the paper does not give.
    keep_sites : bool
        When True, every sample also stores each site's role and pulling angle
        (``self.sites``), for drawing the ants.
    scale : float or None
        Physics-engine units per centimetre. By default 1 for the large load
        and 10 (millimetres) for the small one, so both sit in the size range
        Box2D is built for; Box2D adds a 0.01-unit skin around every shape,
        which is 0.1 mm at scale 1 and 0.01 mm at scale 10.
    switch_pick : str
        How the uninformed ant that switches roles is picked: ``"rate"`` (in
        proportion to its own switching rate, the Gillespie rule for Eq. 6)
        or ``"uniform"`` (uniformly, as the text literally says).
    lifter_faces_out : bool
        When True, an ant that becomes a lifter turns to face straight out
        from the load; by default it keeps the angle it last pulled at.
    fine_path_r_av : float or None
        When given, ``self.fine_path`` sums the load's path (Eq. 2, in cm,
        not yet divided by d_cor) at every physics step with this rav, as
        well as the 0.1 s samples recording it. Off by default.
    record_every : float
        Seconds between recorded samples.
    """

    def __init__(self, load: Load, params: Params, seed: int, board: Board | None = None,
                 start: tuple[float, float, float] = (0.0, 0.0, 0.0), target: tuple[float, float] = (1.0, 0.0),
                 max_step: float = 0.005, record_every: float = 0.1, relax: float = 0.1,
                 keep_sites: bool = False, scale: float | None = None, switch_pick: str = "rate",
                 lifter_faces_out: bool = False, fine_path_r_av: float | None = None) -> None:
        self.load, self.p, self.board = load, params, board
        self.rng = np.random.default_rng(seed)
        if switch_pick not in ("rate", "uniform"):
            raise ValueError(f"switch_pick must be 'rate' or 'uniform', not {switch_pick!r}")
        self.switch_pick, self.lifter_faces_out = switch_pick, lifter_faces_out
        self.scale = scale if scale is not None else (1.0 if load.length >= 5 else 10.0)
        self.mass = params.gamma_lin * params.f0 * params.n_max * relax
        self._c_lin = self._c_rot = 0.0
        self.max_step, self.record_every = max_step, record_every
        self.target = np.array(target, dtype=np.float64) / np.linalg.norm(target)
        self.site_pos, self.site_normal = sites_on_outline(load, params.n_max)
        self.role = np.zeros(params.n_max, dtype=np.int8)
        self.phi = np.zeros(params.n_max)
        self.t = 0.0
        self.trace = Trace()
        self.fine_path_r_av = fine_path_r_av
        self.fine_path: float | None = 0.0 if fine_path_r_av is not None else None
        self.keep_sites = keep_sites
        self.sites: list[tuple[NDArray[np.int8], NDArray[np.float64]]] = []
        self._next_record = 0.0
        self.world = Box2D.b2World(gravity=(0, 0), doSleep=False)
        self.body = self._make_load(start)
        if board is not None:
            self._make_walls(board)
        self._set_damping()

    # ----- construction -------------------------------------------------------------------------

    def _make_load(self, start: tuple[float, float, float]) -> Box2D.b2Body:
        """Create the load as three touching rectangles of even density and total mass ``self.mass``."""
        s, load = self.scale, self.load
        half, w, t = load.length / 2, load.width, load.width / 2
        c = load.centroid_offset()
        rects = [(-half, -load.long_bar / 2, -half + w, load.long_bar / 2),
                 (half - w, -load.short_bar / 2, half, load.short_bar / 2),
                 (-half + w, -t, half - w, t)]
        area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)
        density = self.mass / (area * s * s)
        body = self.world.CreateDynamicBody(position=(start[0] * s, start[1] * s), angle=start[2], bullet=True)
        for x0, y0, x1, y1 in rects:
            vertices = [((x - c) * s, y * s) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            body.CreatePolygonFixture(vertices=vertices, density=density, friction=0.0, restitution=0.0)
        return body

    def _make_walls(self, board: Board) -> None:
        """Create the slit walls and the arena's three closed sides as static bodies."""
        s = self.scale
        far = board.slit2 + board.wall + 3 * self.load.length
        boxes = [*board.walls(far), (-1.0, -1.0, far, 0.0), (-1.0, board.breadth, far, board.breadth + 1.0),
                 (-1.0, 0.0, 0.0, board.breadth)]
        ground = self.world.CreateStaticBody()
        for x0, y0, x1, y1 in boxes:
            ground.CreatePolygonFixture(vertices=[(x0 * s, y0 * s), (x1 * s, y0 * s), (x1 * s, y1 * s),
                                                  (x0 * s, y1 * s)], friction=0.0, restitution=0.0)

    # ----- reading the load ---------------------------------------------------------------------

    def pose(self) -> tuple[float, float, float]:
        """Return the load's centre of mass and angle, (x, y, theta) in cm and radians."""
        c = self.body.worldCenter
        return c[0] / self.scale, c[1] / self.scale, float(self.body.angle)

    def carriers(self) -> int:
        """Return how many ants hold the load."""
        return int((self.role != EMPTY).sum())

    def _kinematics(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
        """Return site offsets from the centre, site normals, site velocities (cm, cm/s) and the angle."""
        angle = float(self.body.angle)
        offsets = _rotate(self.site_pos, angle)
        normals = _rotate(self.site_normal, angle)
        v = np.array(self.body.linearVelocity) / self.scale
        omega = float(self.body.angularVelocity)
        velocities = v + omega * np.column_stack([-offsets[:, 1], offsets[:, 0]])
        return offsets, normals, velocities, angle

    def _gamma(self) -> float:
        """Return the load's linear damping, force per cm/s (Eq. 3)."""
        return self.p.gamma_lin * self.p.f0 * damping_carriers(self.p, self.carriers())

    def _set_damping(self) -> None:
        """Store the damping rates (per second) that follow from the number of carriers (Eq. 3)."""
        n = damping_carriers(self.p, self.carriers())
        self._c_lin = self.p.gamma_lin * self.p.f0 * n / self.mass
        self._c_rot = self.p.gamma_rot * self.p.f0 * n / self.mass

    def _wanted(self, i: int, offsets: NDArray[np.float64], normals: NDArray[np.float64],
                velocities: NDArray[np.float64]) -> float | None:
        """Return the angle from the normal that site i's puller wants, or None to keep its angle."""
        if self.role[i] == INFORMED:
            direction = self._target_direction(offsets[i])
        else:
            direction = velocities[i]
            if not np.any(direction):
                return None
        n = normals[i]
        return math.atan2(n[0] * direction[1] - n[1] * direction[0], n @ direction)

    def _target_direction(self, offset: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the way an informed ant at a site pulls: the target in open space, else the next slit."""
        if self.board is None:
            return self.target
        x, y, _ = self.pose()
        site = np.array([x, y]) + offset
        b = self.board
        if site[0] < b.slit1:
            aim = np.array([b.slit1 + b.wall / 2, b.breadth / 2]) - site
        elif site[0] < b.slit2:
            aim = np.array([b.slit2 + b.wall / 2, b.breadth / 2]) - site
        else:
            return np.array([1.0, 0.0])
        return np.asarray(aim / np.linalg.norm(aim), dtype=np.float64)

    def _pull_directions(self, angle: float) -> NDArray[np.float64]:
        """Return every site's pulling direction in the world frame."""
        return _rotate(self.site_normal, self.phi + angle)

    # ----- the Gillespie step -------------------------------------------------------------------

    def _near_wall(self, offsets: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return which sites are within ``wall_gap`` of a wall or the arena's edge."""
        if self.board is None:
            return np.zeros(len(offsets), dtype=bool)
        x, y, _ = self.pose()
        pts = offsets + np.array([x, y])
        b, gap = self.board, self.p.wall_gap
        near = (pts[:, 1] < gap) | (pts[:, 1] > b.breadth - gap) | (pts[:, 0] < gap)
        for x0, y0, x1, y1 in b.walls(0.0):
            dx = np.maximum.reduce([x0 - pts[:, 0], np.zeros(len(pts)), pts[:, 0] - x1])
            dy = np.maximum.reduce([y0 - pts[:, 1], np.zeros(len(pts)), pts[:, 1] - y1])
            near |= np.hypot(dx, dy) < gap
        result: NDArray[np.bool_] = near
        return result

    def next_event(self) -> str:
        """
        Draw the time and kind of the next event, move the load until then, and apply it.

        Returns
        -------
        str
            The kind of event: attach, forget, switch, detach or reorient.
        """
        p = self.p
        offsets, _normals, velocities, angle = self._kinematics()
        f_loc = self._gamma() * velocities
        pulls = self._pull_directions(angle)
        signal = np.einsum("ij,ij->i", pulls, f_loc)
        near = self._near_wall(offsets)
        empty = np.flatnonzero((self.role == EMPTY) & ~near)
        informed = np.flatnonzero(self.role == INFORMED)
        uninformed = np.flatnonzero((self.role == PULLER) | (self.role == LIFTER))
        pullers = np.flatnonzero((self.role == PULLER) | (self.role == INFORMED))
        switch_each = p.k_c * np.where(self.role[uninformed] == PULLER, np.exp(-signal[uninformed] / p.f_ind),
                                       np.exp(signal[uninformed] / p.f_ind))
        rates = np.array([p.k_on * len(empty), p.k_forget * len(informed), switch_each.sum(),
                          p.k_off * len(uninformed), p.k_orient * len(pullers)])
        total = rates.sum()
        if total <= 0:
            raise RuntimeError("no event can happen: every site is taken and nobody can change")
        wait = math.log(1.0 / self.rng.random()) / total
        self._advance(wait)
        kind = int(np.searchsorted(np.cumsum(rates) / total, self.rng.random(), side="right"))
        if kind == 0:
            i = int(self.rng.choice(empty))
            self.role[i] = INFORMED
            self._reorient(i)
            name = "attach"
        elif kind == 1:
            i = int(self.rng.choice(informed))
            offsets, _normals, velocities, angle = self._kinematics()
            sig = float(self._pull_directions(angle)[i] @ (self._gamma() * velocities[i]))
            self.role[i] = PULLER if self.rng.random() < puller_probability(sig, p) else LIFTER
            if self.role[i] == LIFTER and self.lifter_faces_out:
                self.phi[i] = 0.0
            name = "forget"
        elif kind == 2:
            if self.switch_pick == "uniform":
                i = int(self.rng.choice(uninformed))
            else:
                i = int(self.rng.choice(uninformed, p=switch_each / switch_each.sum()))
            self.role[i] = LIFTER if self.role[i] == PULLER else PULLER
            if self.role[i] == LIFTER and self.lifter_faces_out:
                self.phi[i] = 0.0
            name = "switch"
        elif kind == 3:
            self.role[int(self.rng.choice(uninformed))] = EMPTY
            name = "detach"
        else:
            self._reorient(int(self.rng.choice(pullers)))
            name = "reorient"
        self._set_damping()
        return name

    def _reorient(self, i: int) -> None:
        """Turn site i's puller to its wanted direction, within phi_max of the normal."""
        offsets, normals, velocities, _ = self._kinematics()
        wanted = self._wanted(i, offsets, normals, velocities)
        if wanted is not None:
            self.phi[i] = clip_to_normal(wanted, self.p)

    def _advance(self, duration: float) -> None:
        """Move the load for a while under the pullers' forces, recording samples on the way."""
        end = self.t + duration
        while self.t < end - 1e-12:
            step = min(self.max_step, end - self.t)
            if self.fine_path is not None:
                before = self.pose()
            self._push(step)
            if self.fine_path is not None and self.fine_path_r_av is not None:
                after = self.pose()
                self.fine_path += math.sqrt((after[0] - before[0]) ** 2 + (after[1] - before[1]) ** 2
                                            + (self.fine_path_r_av * (after[2] - before[2])) ** 2)
            self.t += step
            if self.board is not None:
                self._drop_near_walls()
            while self.t >= self._next_record:
                self._record()
                self._next_record += self.record_every

    def _push(self, step: float) -> None:
        """Apply the pullers' total force and torque and step the physics once."""
        pulling = (self.role == PULLER) | (self.role == INFORMED)
        if pulling.any():
            angle = float(self.body.angle)
            forces = self.p.f0 * self._pull_directions(angle)[pulling]
            offsets = _rotate(self.site_pos[pulling], angle)
            total = forces.sum(axis=0) * self.scale
            torque = float((offsets[:, 0] * forces[:, 1] - offsets[:, 1] * forces[:, 0]).sum()) * self.scale ** 2
            self.body.ApplyForceToCenter((float(total[0]), float(total[1])), True)
            self.body.ApplyTorque(torque, True)
        # This Box2D build damps as v (1 - c' dt); c' = c / (1 + c dt) turns that into the
        # implicit v / (1 + c dt), whose steady speed is exactly force / (mass c).
        self.body.linearDamping = self._c_lin / (1 + self._c_lin * step)
        self.body.angularDamping = self._c_rot / (1 + self._c_rot * step)
        self.world.Step(step, 10, 10)

    def _drop_near_walls(self) -> None:
        """Remove carriers that are about to be crushed against a wall."""
        offsets, _, _, _ = self._kinematics()
        crushed = self._near_wall(offsets) & (self.role != EMPTY)
        if crushed.any():
            self.role[crushed] = EMPTY
            self._set_damping()

    def _record(self) -> None:
        """Store one sample of the load's motion and the ants on it."""
        if self.keep_sites:
            self.sites.append((self.role.copy(), self.phi.copy()))
        _offsets, _, velocities, angle = self._kinematics()
        pulling = (self.role == PULLER) | (self.role == INFORMED)
        order = order_parameter(self._pull_directions(angle)[pulling], velocities[pulling])
        x, y, theta = self.pose()
        v = np.array(self.body.linearVelocity) / self.scale
        self.trace.rows.append((self.t, x, y, theta, float(v[0]), float(v[1]), float(self.body.angularVelocity),
                                float(self.carriers()), float((self.role == INFORMED).sum()),
                                float(pulling.sum()), order))

    def run(self, duration: float) -> Trace:
        """
        Run the colony until a time.

        Parameters
        ----------
        duration : float
            The time to stop at, in seconds from the start.

        Returns
        -------
        Trace
            Every sample recorded so far.
        """
        while self.t < duration:
            self.next_event()
        return self.trace
