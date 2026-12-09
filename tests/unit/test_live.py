"""
Unit tests for the live view: reading growing turn records and describing what to draw.
"""

import json
import os
from pathlib import Path

import pytest

from piano_movers.ants import EMPTY, LIFTER, PULLER
from piano_movers.geometry import ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD
from piano_movers.live import (
    STALE_SECONDS,
    TurnLog,
    ant_kinds,
    brain,
    catalogue,
    lanes,
    outcome,
    panel,
    scale,
    sight,
    view,
)

pytestmark = pytest.mark.unit

SITES = 6
NOW = 2_000_000_000.0


def row(turn: int, roles: list[int], state: str = "a", events: dict[str, list[int]] | None = None) -> dict[str, object]:
    """Return one turn's record in the shape step7_ai_run.py writes."""
    return {"turn": turn, "t": float(turn), "x": 1.0, "y": 0.9, "theta": 0.0, "state": state,
            "holders": sum(r != EMPTY for r in roles), "roles": roles, "phi": [0.0] * len(roles),
            "spent": 0.01 * turn, "wall_seconds": 1.0, "events": events or {}}


def make_run(root: Path, name: str, vision: str, seed: int, rows: list[dict[str, object]],
             result: dict[str, object] | None = None) -> Path:
    """Write a run folder with a config, a turn record and, if given, a result."""
    run = root / name
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"vision": vision, "seed": seed, "model": "claude-haiku-5-5",
                                                 "condition": "small, with skirt", "cap_usd": 0.6,
                                                 "max_turns": 900, "brain": "model"}))
    (run / "turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if result is not None:
        (run / "results.json").write_text(json.dumps(result))
    return run


class TestTurnLog:
    """Test suite for TurnLog, which reads a turn record as it grows."""

    def test_reads_only_new_complete_lines(self, tmp_path: Path) -> None:
        """Rows appended after a refresh are added; a half-written last line waits for the next refresh."""
        path = tmp_path / "turns.jsonl"
        path.write_text(json.dumps(row(1, [EMPTY] * SITES)) + "\n")
        log = TurnLog(path)
        log.refresh()
        with path.open("a") as sink:
            sink.write(json.dumps(row(2, [EMPTY] * SITES)) + "\n" + '{"turn": 3')
        assert [r["turn"] for r in log.refresh()] == [1, 2]


class TestAntKinds:
    """Test suite for ant_kinds, which names what each holding ant is doing."""

    def test_new_arrival_knows_the_way_then_pulls(self) -> None:
        """An ant that arrived under 11.1 s ago still knows the way; one holding longer is a plain puller."""
        rows = [row(t, [PULLER] + [EMPTY] * (SITES - 1)) for t in range(1, 20)]
        rows[-1]["roles"] = [PULLER, PULLER, LIFTER] + [EMPTY] * (SITES - 3)
        assert ant_kinds(rows)[:3] == ["pulling", "informed", "holding"]


class TestLanes:
    """Test suite for lanes and panel."""

    def test_lane_shows_running_seed_and_lists_finished_ones(self, tmp_path: Path) -> None:
        """A lane shows the seed still running and lists the seeds already finished with their outcome."""
        make_run(tmp_path, "haiku-grip-seed1", "grip", 1, [row(1, [EMPTY] * SITES)],
                 {"stopped_by": "solved", "turns": 614, "spent_usd": 0.41, "path_dcor": 115.6})
        make_run(tmp_path, "haiku-grip-seed2", "grip", 2, [row(1, [EMPTY] * SITES), row(2, [EMPTY] * SITES)])
        found = lanes([tmp_path], ["haiku-"])
        assert (found["haiku-grip"][-1].name, len(found["haiku-grip"])) == ("haiku-grip-seed2", 2)

    def test_panel_reports_turn_status_and_totals(self, tmp_path: Path) -> None:
        """The panel for a running seed gives its turn, its status and its event totals so far."""
        rows = [row(1, [PULLER] + [EMPTY] * (SITES - 1), events={"arrived": [0]}),
                row(2, [EMPTY] * SITES, state="b", events={"knocked": [0]})]
        run = make_run(tmp_path, "haiku-load-seed1", "load", 1, rows)
        logs: dict[Path, TurnLog] = {}
        os.utime(run / "turns.jsonl", (NOW, NOW))
        got = panel([run], logs, ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, NOW)
        assert (got["turn"], got["state"], got["status"], got["totals"]) == (
            2, "b", "running", {"arrived": 1, "knocked": 1, "let_go": 0})

    def test_panel_lists_finished_seeds(self, tmp_path: Path) -> None:
        """Finished seeds appear with how they stopped, their turns and their spend."""
        done = make_run(tmp_path, "haiku-board-seed1", "board", 1, [row(1, [EMPTY] * SITES)],
                        {"stopped_by": "solved", "turns": 700, "spent_usd": 0.9, "path_dcor": 80.0})
        running = make_run(tmp_path, "haiku-board-seed2", "board", 2, [row(1, [EMPTY] * SITES)])
        got = panel([done, running], {}, ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, NOW)
        assert got["finished"] == [{"run": "haiku-board-seed1", "seed": 1, "stopped_by": "solved", "turns": 700, "spent": 0.9, "path": 80.0}]


class TestPastRuns:
    """Test suite for describing finished and stopped runs."""

    def test_outcome_shortens_a_spending_cap_reason(self, tmp_path: Path) -> None:
        """A run stopped by its cap reads "spending cap", without the long explanation after it."""
        run = make_run(tmp_path, "haiku-load-seed1", "load", 1, [row(1, [EMPTY] * SITES)],
                       {"stopped_by": "spending cap: $0.99 spent; the next 6 calls could cost $0.01"})
        assert outcome(run, NOW) == "spending cap"

    def test_outcome_calls_a_silent_run_without_result_stopped_early(self, tmp_path: Path) -> None:
        """A run with no result whose record stopped growing was stopped by hand, not still running."""
        run = make_run(tmp_path, "ai-small-seed1", "grip", 1, [row(1, [EMPTY] * SITES)])
        os.utime(run / "turns.jsonl", (NOW - STALE_SECONDS - 1, NOW - STALE_SECONDS - 1))
        assert outcome(run, NOW) == "stopped early"

    def test_brain_names_model_and_thinking(self) -> None:
        """The model id becomes a readable name, with thinking on or off."""
        assert brain({"brain": "model", "model": "claude-haiku-5-5", "thinking": "disabled"}) == "Haiku 5.5, thinking off"

    def test_view_at_an_earlier_turn_counts_only_events_so_far(self, tmp_path: Path) -> None:
        """Replaying a run up to turn 1 shows turn 1 and only the events that had happened by then."""
        rows = [row(1, [PULLER] + [EMPTY] * (SITES - 1), events={"arrived": [0]}),
                row(2, [EMPTY] * SITES, state="b", events={"knocked": [0]})]
        run = make_run(tmp_path, "haiku-load-seed1", "load", 1, rows)
        got = view(run, rows[:1], ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, NOW)
        assert (got["turn"], got["totals"]) == (1, {"arrived": 1, "knocked": 0, "let_go": 0})

    def test_catalogue_lists_every_run_newest_first(self, tmp_path: Path) -> None:
        """Runs from every batch appear, the most recently active first."""
        old = make_run(tmp_path, "ai-nothink-grip-seed1", "grip", 1, [row(1, [EMPTY] * SITES)])
        new = make_run(tmp_path, "haiku-grip-seed1", "grip", 1, [row(1, [EMPTY] * SITES)])
        os.utime(old / "turns.jsonl", (NOW - 500, NOW - 500))
        os.utime(new / "turns.jsonl", (NOW, NOW))
        assert [r["run"] for r in catalogue([tmp_path], {}, NOW)] == ["haiku-grip-seed1", "ai-nothink-grip-seed1"]

    def test_catalogue_takes_turns_and_spend_of_a_finished_run_from_its_result(self, tmp_path: Path) -> None:
        """A finished run shows the turns and spend its result records, not a count of logged turns."""
        make_run(tmp_path, "haiku-load-seed1", "load", 1, [row(1, [EMPTY] * SITES), row(2, [EMPTY] * SITES)],
                 {"stopped_by": "spending cap: $0.98 spent", "turns": 3, "spent_usd": 0.98, "path_dcor": 5.0})
        got = catalogue([tmp_path], {}, NOW)[0]
        assert (got["turns"], got["spent"]) == (3, 0.98)

    def test_view_of_a_run_without_event_records_has_no_totals(self, tmp_path: Path) -> None:
        """A run made before events were recorded reports no totals, rather than zero events."""
        rows = [row(1, [EMPTY] * SITES)]
        del rows[0]["events"]
        run = make_run(tmp_path, "ai-small-seed1", "grip", 1, rows)
        assert view(run, rows, ANT_SIM_SMALL, ANT_SIM_SMALL_SKIRT_LOAD, NOW)["totals"] is None


class TestMixedColonies:
    """Test suite for showing mixed colonies."""

    def test_each_arm_gets_its_own_lane_after_the_earlier_batch(self, tmp_path: Path) -> None:
        """Two arms at the same vision are separate lanes, ordered after the batch named first."""
        make_run(tmp_path, "haiku-load-seed1", "load", 1, [row(1, [EMPTY] * SITES)])
        make_run(tmp_path, "mix-hold-load-seed1", "load", 1, [row(1, [EMPTY] * SITES)])
        make_run(tmp_path, "mix-dice-load-seed1", "load", 1, [row(1, [EMPTY] * SITES)])
        assert list(lanes([tmp_path], ["haiku-", "mix-"])) == ["haiku-load", "mix-dice-load", "mix-hold-load"]

    def test_brain_names_pure_chance_ants(self) -> None:
        """A pure-chance baseline run is named as such, not as rule ants."""
        assert brain({"brain": "dice", "model": "claude-sonnet-5-5"}) == "pure-chance ants (no model)"

    def test_sight_of_ants_without_a_model_is_none(self) -> None:
        """Rule and pure-chance ants read no view, whatever vision the run's settings name."""
        assert [sight({"brain": b, "vision": "grip"}) for b in ("rule", "dice", "model")] == ["none", "none", "grip"]

    def test_brain_names_the_extra_ants(self) -> None:
        """A mixed colony's label says how many extra ants it has and what they do."""
        config = {"brain": "model", "model": "claude-haiku-5-5", "thinking": "disabled", "rule_ants": 3, "rule_kind": "hold"}
        assert brain(config) == "Haiku 5.5, thinking off, plus 3 ants that only hold on"

    def test_scale_names_the_large_load_and_colony_size(self) -> None:
        """A large-load run is labelled with its load and its number of agents, so it is not mistaken for a small one."""
        assert scale({"condition": "large, with skirt", "agents": 100}) == "large load, 100 agents"

    def test_scale_of_a_small_load_run_is_none(self) -> None:
        """Small-load runs, the usual kind, carry no extra label."""
        assert scale({"condition": "small, with skirt", "agents": 30}) is None


class TestThinkingLabel:
    """Test suite for naming the thinking setting of a run."""

    def test_brain_names_high_thinking(self) -> None:
        """A run made with thinking at high effort says so."""
        assert brain({"brain": "model", "model": "claude-haiku-5-5", "thinking": "high"}) == "Haiku 5.5, thinking high"
