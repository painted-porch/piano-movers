"""
Write every past run's action marks beside the reasons from its call log.

Usage
-----
    .venv/bin/python scripts/join_reasons.py ~/marcus-experiments/piano-movers ~/marcus-experiments/piano-movers-reasons

For each run folder under the first path that holds both ``data/marcus.db``
and ``brain-calls.jsonl``, writes ``<out>/<run>/marks-with-reasons.jsonl`` and
``<out>/<run>/summary.json``, then ``<out>/summary.json`` over all runs. The run
files are only read (SQLite immutable mode); the summaries carry each file's
SHA-256 before and after, and the command fails if any changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from piano_movers.join_reasons import join_run


def main() -> int:
    """Join every run under the root and write the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    runs = sorted(p.parent.parent for p in args.root.rglob("data/marcus.db") if (p.parent.parent / "brain-calls.jsonl").is_file())
    totals = {"runs": 0, "marks": 0, "marks_with_reason": 0, "turns_disagreeing": 0, "acting_rounds": 0, "board_turns_with_model_marks": 0,
              "marks_without_call": 0, "calls_with_an_action": 0,
              "calls_with_an_action_but_no_mark": 0, "all_files_unchanged": True}
    per_run = []
    for run in runs:
        rows, summary = join_run(run)
        dest = args.out / run.relative_to(args.root)
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "marks-with-reasons.jsonl").open("w") as sink:
            for row in rows:
                sink.write(json.dumps(row) + "\n")
        (dest / "summary.json").write_text(json.dumps(summary, indent=1))
        per_run.append({"run": str(run.relative_to(args.root)), **{k: summary[k] for k in (
            "marks", "marks_with_reason", "turns_disagreeing", "acting_rounds", "board_turns_with_model_marks", "marks_without_call", "calls_with_an_action", "calls_with_an_action_but_no_mark",
            "files_unchanged")}})
        totals["runs"] += 1
        for key in ("marks", "marks_with_reason", "turns_disagreeing", "acting_rounds", "board_turns_with_model_marks", "marks_without_call", "calls_with_an_action",
                    "calls_with_an_action_but_no_mark"):
            totals[key] += summary[key]
        totals["all_files_unchanged"] = totals["all_files_unchanged"] and summary["files_unchanged"]
        print(f"{run.relative_to(args.root)}: {summary['marks']} marks, {summary['marks_with_reason']} with a reason, "
              f"{summary['marks_without_call']} without a call, unchanged {summary['files_unchanged']}", flush=True)
    (args.out / "summary.json").write_text(json.dumps({"totals": totals, "runs": per_run}, indent=1))
    print(json.dumps(totals, indent=1))
    return 0 if totals["all_files_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
