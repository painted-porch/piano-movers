"""
Unit tests for the site's facts: every number on the piano-movers pages is read from run records by these helpers.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "site"))

from facts import actions, call_times, fisher_greater, read_run, solved_by, turn_blocks

pytestmark = pytest.mark.unit


def _run(folder: Path, config: dict, states: list[str], result: dict | None = None, spend: dict | None = None,
         calls: list[dict] | None = None) -> Path:
    """Write a small fake run folder: its settings, one turn per state, and optionally its result, spend and calls."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "turns.jsonl").write_text("\n".join(
        json.dumps({"turn": i + 1, "state": s, "spent": 0.01 * (i + 1), "holders": 3, "wall_seconds": 0.5})
        for i, s in enumerate(states)))
    if result is not None:
        (folder / "results.json").write_text(json.dumps(result))
    if spend is not None:
        (folder / "spend.json").write_text(json.dumps(spend))
    if calls is not None:
        (folder / "brain-calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
    return folder


CONFIG = {"brain": "model", "model": "claude-haiku-5-5", "thinking": "disabled", "vision": "load", "seed": 2,
          "cap_usd": 1.0, "agents": 30, "condition": "small, with skirt"}


class TestReadRun:
    """Test suite for reading one run folder into the facts the pages use."""

    def test_solved_run_reports_turns_and_spend_from_its_result(self, tmp_path: Path) -> None:
        """A finished run's turns and spend come from its results.json."""
        run = _run(tmp_path / "r", CONFIG, ["a", "b", "c", "h"],
                   result={"stopped_by": "solved", "turns": 4, "spent_usd": 0.12})
        fact = read_run(run)
        assert (fact["outcome"], fact["turns"], fact["spent"]) == ("solved", 4, 0.12)

    def test_cap_stop_is_named_spending_limit(self, tmp_path: Path) -> None:
        """A run stopped by its cap is reported as stopped by its spending limit."""
        run = _run(tmp_path / "r", CONFIG, ["a", "b"],
                   result={"stopped_by": "spending cap: $0.98 spent", "turns": 2, "spent_usd": 0.98})
        assert read_run(run)["outcome"] == "spending limit"

    def test_run_without_result_takes_turns_from_its_log_and_spend_from_spend_file(self, tmp_path: Path) -> None:
        """A run stopped by hand has no result; its turns are its logged turns and its spend its spend.json."""
        run = _run(tmp_path / "r", CONFIG, ["a", "b", "b"], spend={"spent_usd": 25.87})
        fact = read_run(run, stopped="stopped by hand in the dead end")
        assert (fact["outcome"], fact["turns"], fact["spent"]) == ("stopped by hand in the dead end", 3, 25.87)

    def test_dead_end_turns_count_turns_in_state_b(self, tmp_path: Path) -> None:
        """Turns in the dead end are the turns whose recorded state is b."""
        run = _run(tmp_path / "r", CONFIG, ["a", "b", "b", "a", "b", "c"],
                   result={"stopped_by": "max turns", "turns": 6, "spent_usd": 0.5})
        assert read_run(run)["dead_end_turns"] == 3


class TestSolvedBy:
    """Test suite for judging a run at a fixed turn."""

    def test_run_solved_after_the_judging_turn_does_not_count(self, tmp_path: Path) -> None:
        """A run that solved at turn 819 has not solved by turn 620."""
        run = _run(tmp_path / "r", CONFIG, ["a"], result={"stopped_by": "solved", "turns": 819, "spent_usd": 4.4})
        assert solved_by(read_run(run), 620) is False

    def test_run_solved_before_the_judging_turn_counts(self, tmp_path: Path) -> None:
        """A run that solved at turn 250 has solved by turn 620."""
        run = _run(tmp_path / "r", CONFIG, ["a"], result={"stopped_by": "solved", "turns": 250, "spent_usd": 0.2})
        assert solved_by(read_run(run), 620) is True


class TestActions:
    """Test suite for counting what the ants chose."""

    def test_counts_pulls_holds_and_let_goes(self, tmp_path: Path) -> None:
        """Every answered call is counted by its action."""
        calls = [{"turn": 1, "action": ["pull", 10.0]}, {"turn": 1, "action": ["hold", 0.0]},
                 {"turn": 2, "action": ["hold", 0.0]}, {"turn": 2, "action": ["let_go", 0.0]}]
        run = _run(tmp_path / "r", CONFIG, ["a", "b"], calls=calls)
        assert actions(run) == {"pull": 1, "hold": 2, "let_go": 1, "answers": 4}

    def test_counts_only_answers_given_in_a_state(self, tmp_path: Path) -> None:
        """With a state named, only answers given while the load was in that state (the turn before) count."""
        calls = [{"turn": 2, "action": ["hold", 0.0]}, {"turn": 3, "action": ["pull", 5.0]}]
        run = _run(tmp_path / "r", CONFIG, ["a", "b", "c"], calls=calls)
        assert actions(run, state="b") == {"pull": 1, "hold": 0, "let_go": 0, "answers": 1}


class TestFisher:
    """Test suite for the one-sided Fisher exact test used on solved counts."""

    def test_four_of_five_against_none_of_five(self) -> None:
        """4 of 5 against 0 of 5 arises by chance 5 times in 210 (p = 0.024), as recorded in the notebook."""
        assert fisher_greater(4, 5, 0, 5) == pytest.approx(5 / 210)

    def test_five_of_five_against_none_of_five(self) -> None:
        """5 of 5 against 0 of 5 arises by chance once in 252 (p = 0.004)."""
        assert fisher_greater(5, 5, 0, 5) == pytest.approx(1 / 252)


class TestCallTimes:
    """Test suite for the median time of one kind of call, early and late in a run."""

    def test_first_and_last_quarter_medians_of_the_named_tool(self, tmp_path: Path) -> None:
        """The medians come from the first and last quarter of that tool's calls, in order; other tools are ignored."""
        calls = [{"tool": "query_project_history", "ms": ms, "ok": True} for ms in (1, 2, 3, 4, 5, 6, 7, 8)]
        calls.insert(3, {"tool": "give_opinion", "ms": 999, "ok": True})
        run = _run(tmp_path / "r", CONFIG, ["a"])
        (run / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
        assert call_times(run, "query_project_history") == {"first": 1.5, "last": 7.5, "calls": 8, "failed": 0}


class TestTurnBlocks:
    """Test suite for summarising a run's turns in blocks."""

    def test_medians_of_holders_and_seconds_per_block_of_turns(self) -> None:
        """Each block reports its first and last turn and the middle value of holders and seconds; a short last block is kept."""
        rows = [{"turn": i + 1, "holders": h, "wall_seconds": w}
                for i, (h, w) in enumerate([(1, 1.0), (3, 3.0), (5, 2.0), (10, 9.0), (20, 30.0)])]
        assert turn_blocks(rows, size=2) == [
            {"first": 1, "last": 2, "holders": 2.0, "seconds": 2.0},
            {"first": 3, "last": 4, "holders": 7.5, "seconds": 5.5},
            {"first": 5, "last": 5, "holders": 20, "seconds": 30.0},
        ]


def test_front_page_card_closes_every_div_it_opens() -> None:
    """The front-page card is pasted into the site's grid, so it must close the divs it opens and no others."""
    card = (Path(__file__).resolve().parents[2] / "site" / "front-page-card.html").read_text()

    assert card.count("<div") == card.count("</div>")


def test_stalls_counts_the_runs_that_did_not_get_out() -> None:
    """A group that got out 0 times in 3 stalled in all 3, and one that got out once in 5 stalled in 4."""
    from page_story import stalls

    assert (stalls({"solved": 0, "n": 3}), stalls({"solved": 1, "n": 5})) == ("in all 3 runs", "in 4 runs of 5")
