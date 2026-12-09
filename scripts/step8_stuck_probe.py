"""
Step 8: send recorded messages from stuck colony moments to other brains, and count what they would do.

For each wider vision setting (load, board), it picks 30 moments when the load
sat in the dead end (state b) and 30 when it was in the start chamber (state
a), from the Haiku batch's runs, each with the exact message the ant was sent.
Each moment is asked 3 times, unchanged and under the run's own instructions,
of four brains, cheapest first: Haiku with thinking off (does the replay
reproduce the run?), Haiku with thinking on, Sonnet with thinking off and
Sonnet with thinking on. No load moves and no run is resumed.

Without ``--go`` it prints the plan and spends nothing. With ``--go`` it calls
the models; it stops before any call that could take spending past
``--stop-usd``, and stops altogether if a brain's first 10 calls average more
than 1.5 times their estimated price.

What it leaves in OUT_DIR: ``plan.json`` (settings and the picked moments),
``calls.jsonl`` (every call), ``summary.json`` (counts per brain, vision and
situation, beside what the Haiku ants actually chose in the run).

Other brains (``--brain opus --brain fable``) can be asked the same moments
again (``--moments-from`` an earlier ``plan.json``), for one situation only
(``--situation``).

Usage
-----
    .venv/bin/python scripts/step8_stuck_probe.py OUT_DIR            # plan only
    .venv/bin/python scripts/step8_stuck_probe.py OUT_DIR --go       # ask; stop line $10
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from step4_puzzle import CONDITIONS

from piano_movers.ant_brain import parse_action, system_prompt
from piano_movers.model_ants import MODELS
from piano_movers.probe import load_moments, pick, tally, toward_opening

STEP7 = Path.home() / "marcus-experiments/piano-movers/step7"
SOURCES = {"load": ["haiku-load-seed1", "haiku-load-seed2"], "board": ["haiku-board-seed1", "haiku-board-seed2"]}
SITUATIONS = {"stuck in the dead end": {"b"}, "in the start chamber": {"a"}}
#: name, model, thinking setting (None sends none), output allowance, estimated dollars per call.
BRAIN_TABLE: dict[str, tuple[str, str, dict[str, str] | None, int, float]] = {
    "haiku-off": ("Haiku 5.5, thinking off", "claude-haiku-5-5", {"type": "disabled"}, 4096, 0.00022),
    "haiku-on": ("Haiku 5.5, thinking on", "claude-haiku-5-5", {"type": "adaptive"}, 8192, 0.0011),
    "sonnet-off": ("Sonnet 5.5, thinking off", "claude-sonnet-5-5", {"type": "between_tools"}, 4096, 0.005),
    "sonnet-on": ("Sonnet 5.5, thinking on", "claude-sonnet-5-5", {"type": "adaptive"}, 8192, 0.015),
    # Opus 5.5 and Fable 5.2 cannot turn thinking off; no setting is sent, so each thinks at its default effort.
    "opus": ("Opus 5.5, thinking (default effort)", "claude-opus-5-5", None, 8192, 0.028),
    "fable": ("Fable 5.2, thinking (default effort)", "claude-fable-5-2", None, 8192, 0.056),
}
DEFAULT_BRAINS = ("haiku-off", "haiku-on", "sonnet-off", "sonnet-on")
FIRST = 10
TOO_DEAR = 1.5


def main() -> int:
    """Plan the probe, and with ``--go`` run it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--stop-usd", type=float, default=10.0)
    parser.add_argument("--per", type=int, default=30, help="moments per vision and situation")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--brain", action="append", choices=sorted(BRAIN_TABLE),
                        help="brains to ask, cheapest first; repeat (default: the two Haiku and two Sonnet settings)")
    parser.add_argument("--moments-from", type=Path, help="reuse the moments of an earlier probe's plan.json")
    parser.add_argument("--situation", choices=sorted(SITUATIONS), help="ask only the moments of one situation")
    args = parser.parse_args()
    board = CONDITIONS["small, with skirt"][0]
    brains = [BRAIN_TABLE[key] for key in (args.brain or DEFAULT_BRAINS)]
    moments: list[dict[str, Any]] = []
    for vision, runs in SOURCES.items() if args.moments_from is None else []:
        for situation, states in SITUATIONS.items():
            found = [m for run in runs for m in load_moments(STEP7 / run, states)]
            for m in pick(found, args.per, args.seed):
                moments.append({**m, "vision": vision, "situation": situation, "id": len(moments)})
    if args.moments_from is not None:
        moments = json.loads(args.moments_from.read_text())["moments"]
    if args.situation is not None:
        moments = [m for m in moments if m["situation"] == args.situation]
    asks = len(moments) * args.repeats
    estimate = sum(est for *_, est in brains) * asks
    print(f"{len(moments)} moments x {args.repeats} repeats = {asks} calls per brain; "
          f"estimated ${estimate:.2f} in all; stop line ${args.stop_usd:.2f}")
    for name, *_, est in brains:
        print(f"  {name}: about ${est * asks:.2f}")
    if not args.go:
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    (args.out / "plan.json").write_text(json.dumps({
        "piano_movers": code, "stop_usd": args.stop_usd, "repeats": args.repeats, "seed": args.seed,
        "brains": [{"name": n, "model": m, "thinking": t, "max_tokens": k, "estimate_usd": e} for n, m, t, k, e in brains],
        "sources": SOURCES, "moments_from": str(args.moments_from) if args.moments_from else None, "situations": {k: sorted(v) for k, v in SITUATIONS.items()}, "moments": moments,
    }, indent=1))
    import anthropic

    key = os.environ.get("CLAUDE_API_KEY")
    if not key:
        raise SystemExit("CLAUDE_API_KEY is not set")
    client = anthropic.Anthropic(api_key=key, timeout=180.0, max_retries=2)
    lock = threading.Lock()
    spent = [0.0]
    rows: list[dict[str, Any]] = []
    stopped = ""

    def ask(brain: tuple[str, str, dict[str, str] | None, int, float], m: dict[str, Any], repeat: int) -> None:
        name, model, thinking, max_tokens, _ = brain
        price = MODELS[model]
        request: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "system": system_prompt(m["vision"]),
                                   "messages": [{"role": "user", "content": m["prompt"]}]}
        if thinking is not None:
            request["thinking"] = thinking
        row: dict[str, Any] = {"brain": name, "model": model, "moment": m["id"], "vision": m["vision"],
                               "situation": m["situation"], "repeat": repeat}
        begun = time.perf_counter()
        try:
            reply = client.messages.create(**request)
        except Exception as error:  # noqa: BLE001 - a failed call is recorded and charged its worst case
            usd = (len(request["system"] + m["prompt"]) / 2 * price[0] + max_tokens * price[1]) / 1e6
            row.update(ok=False, error=str(error)[:500], usd=usd, action=None)
        else:
            text = "".join(str(getattr(b, "text", "")) for b in reply.content if getattr(b, "type", "") == "text")
            action = parse_action(text)
            tin, tout = int(reply.usage.input_tokens), int(reply.usage.output_tokens)
            row.update(ok=True, answer=text.strip(), action=None if action is None else [action.kind, action.angle_deg],
                       thinking_blocks=sum(getattr(b, "type", "") == "thinking" for b in reply.content),
                       input_tokens=tin, output_tokens=tout, usd=(tin * price[0] + tout * price[1]) / 1e6,
                       stop_reason=getattr(reply, "stop_reason", None))
        row["ms"] = round((time.perf_counter() - begun) * 1000, 1)
        with lock:
            spent[0] += row["usd"]
            rows.append(row)
            with (args.out / "calls.jsonl").open("a") as sink:
                sink.write(json.dumps(row) + "\n")

    def worst(brain: tuple[str, str, dict[str, str] | None, int, float], m: dict[str, Any]) -> float:
        price = MODELS[brain[1]]
        return (len(system_prompt(m["vision"]) + m["prompt"]) / 2 * price[0] + brain[3] * price[1]) / 1e6

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for brain in brains:
            jobs = [(m, r) for r in range(args.repeats) for m in moments]
            done = 0
            while done < len(jobs) and not stopped:
                size = FIRST if done == 0 else args.workers
                chunk = jobs[done:done + size]
                if spent[0] + sum(worst(brain, m) for m, _ in chunk) > args.stop_usd:
                    stopped = f"stop line: ${spent[0]:.4f} spent before {brain[0]}'s call {done + 1}"
                    break
                list(pool.map(ask, [brain] * len(chunk), [m for m, _ in chunk], [r for _, r in chunk]))
                done += len(chunk)
                if done == len(chunk):
                    first = [r for r in rows if r["brain"] == brain[0]]
                    mean = sum(r["usd"] for r in first) / len(first)
                    failed = sum(not r["ok"] for r in first)
                    print(f"{brain[0]}: first {len(first)} calls averaged ${mean:.5f} (estimate ${brain[4]:.5f}), "
                          f"{failed} failed", flush=True)
                    if failed == len(first):
                        stopped = f"{brain[0]}: all of its first {len(first)} calls failed: {first[0].get('error')}"
                    elif mean > TOO_DEAR * brain[4]:
                        stopped = f"{brain[0]}: first {len(first)} calls averaged ${mean:.5f}, over 1.5 x ${brain[4]:.5f}"
            print(f"{brain[0]}: {done} calls; ${spent[0]:.4f} spent so far", flush=True)
            if stopped:
                break

    by_id = {m["id"]: m for m in moments}
    groups: dict[tuple[str, str, str], list[tuple[list[Any] | None, bool | None]]] = {}
    for m in moments:
        groups.setdefault(("Haiku 5.5, thinking off, in the run itself", m["vision"], m["situation"]), []).append(
            (m["action"], toward_opening(m["sense"], m["action"], board)))
    for r in rows:
        m = by_id[r["moment"]]
        groups.setdefault((r["brain"], r["vision"], r["situation"]), []).append(
            (r["action"], toward_opening(m["sense"], r["action"], board)))
    summary = {
        "stopped": stopped or None, "spent_usd": round(spent[0], 4), "stop_usd": args.stop_usd, "calls": len(rows),
        "failed": sum(not r["ok"] for r in rows),
        "spent_by_brain": {n: round(sum(r["usd"] for r in rows if r["brain"] == n), 4) for n, *_ in brains},
        "counts": [{"brain": b, "vision": v, "situation": s, **tally([a for a, _ in g], [t for _, t in g])}
                   for (b, v, s), g in groups.items()],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
