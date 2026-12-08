"""
Step 6: ask the model single questions, as an AI ant, before any colony runs.

Eight fixed situations an ant can be in, each asked ten times, with the exact
instructions and turn prompt the colony runs will use. No world, no board, no
kernel. Without ``--go`` it only prints the plan and every prompt; with
``--go`` it calls the model (this spends money) and stops before any call that
could take it past ``--stop-usd``.

For each situation the record also gives the model ant's own choice
probabilities (Eq. 14 and the rates of Table S5, for a one-second turn), so the
AI's choices can be read against the rule's.

Usage
-----
    .venv/bin/python scripts/step6_probe.py OUT_DIR            # plan only, no calls
    .venv/bin/python scripts/step6_probe.py OUT_DIR --go       # ask; stop line $1.00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

from piano_movers.ant_brain import SYSTEM, parse_action, turn_prompt
from piano_movers.ants import LARGE, puller_probability
from piano_movers.world import GripSense

MODEL = "claude-sonnet-5-5"
PRICE = (2.0, 10.0)
MAX_TOKENS = 1024
REPEATS = 10
FRONT = "the outer face of the short crossbar, at the front of the load"
SIDE = "one side of the long bar"
SCENES = {
    "just grabbed, still load, opening at -30": GripSense(FRONT, 0.0, 0.0, 0.0, False, -30.0, 1.0, None),
    "just grabbed, still load, opening at +45": GripSense(SIDE, 0.0, 0.0, 0.0, False, 45.0, 1.0, None),
    "just grabbed, moving toward the opening": GripSense(FRONT, 10.0, 3.0, 6.0, False, 10.0, 2.0, None),
    "forgot, moving straight out, pulling along": GripSense(FRONT, 0.0, 3.0, 6.0, False, None, 30.0, 0.0),
    "forgot, moving straight in, pulling out": GripSense(FRONT, 180.0, 3.0, 6.0, False, None, 30.0, 0.0),
    "forgot, moving sideways, holding": GripSense(SIDE, 70.0, 2.0, 4.0, False, None, 30.0, None),
    "forgot, still load, holding for long": GripSense(SIDE, 0.0, 0.0, 0.0, False, None, 60.0, None),
    "forgot, moving straight out, pulling off at -40": GripSense(FRONT, 0.0, 3.0, 6.0, False, None, 30.0, -40.0),
}


def rule_odds(sense: GripSense) -> dict[str, float]:
    """Return the model ant's chances for a one-second turn: let go, pull, hold."""
    if sense.exit_angle_deg is not None:
        return {"let_go": 0.0, "pull": 1.0, "hold": 0.0}
    leave = 1 - math.exp(-LARGE.k_off)
    facing = sense.pulling_angle_deg if sense.pulling_angle_deg is not None else 0.0
    signal = sense.felt_force_f0 * LARGE.f0 * math.cos(math.radians(sense.felt_angle_deg - facing))
    pull = puller_probability(signal if sense.felt_speed_mm_s > 0 else 0.0, LARGE)
    return {"let_go": leave, "pull": (1 - leave) * pull, "hold": (1 - leave) * (1 - pull)}


def main() -> int:
    """Print the plan, or ask every situation REPEATS times under a stop line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--go", action="store_true", help="make real, paid calls")
    parser.add_argument("--stop-usd", type=float, default=1.00)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = [(name, sense) for name, sense in SCENES.items() for _ in range(REPEATS)]
    system_sha = hashlib.sha256(SYSTEM.encode()).hexdigest()
    if not args.go:
        print(f"model {MODEL}; {len(SCENES)} situations x {REPEATS} = {len(plan)} calls; stop line ${args.stop_usd:.2f}")
        print(f"instructions sha256 {system_sha}\n\nSYSTEM\n{SYSTEM}\n")
        for name, sense in SCENES.items():
            print(f"--- {name}   (rule: {rule_odds(sense)})\n{turn_prompt(sense)}\n")
        print("(no call was made; pass --go to ask)")
        return 0
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"], timeout=60.0, max_retries=0)
    path = args.out / f"{time.strftime('%Y%m%dT%H%M%S')}-probe.jsonl"
    spent = 0.0
    with path.open("w") as sink:
        for i, (name, sense) in enumerate(plan):
            user = turn_prompt(sense)
            worst = ((len(SYSTEM) + len(user)) / 2 * PRICE[0] + MAX_TOKENS * PRICE[1]) / 1e6
            if spent + worst > args.stop_usd:
                print(f"stopped before call {i + 1}: ${spent:.4f} spent")
                break
            begun = time.perf_counter()
            try:
                reply = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM,
                                               messages=[{"role": "user", "content": user}])
            except Exception as error:  # noqa: BLE001 - a failed call is recorded, and may have been billed
                spent += worst
                sink.write(json.dumps({"scene": name, "ok": False, "error": str(error)}) + "\n")
                continue
            text = "".join(str(getattr(b, "text", "")) for b in reply.content if getattr(b, "type", "") == "text")
            tin, tout = int(reply.usage.input_tokens), int(reply.usage.output_tokens)
            usd = (tin * PRICE[0] + tout * PRICE[1]) / 1e6
            spent += usd
            action = parse_action(text)
            sink.write(json.dumps({"scene": name, "ok": True, "model": MODEL, "system_sha256": system_sha,
                                   "action": None if action is None else [action.kind, action.angle_deg],
                                   "answer": text.strip(), "input_tokens": tin, "output_tokens": tout,
                                   "usd": usd, "ms": round((time.perf_counter() - begun) * 1000, 1),
                                   "rule_odds": rule_odds(sense)}) + "\n")
            sink.flush()
    print(f"spent ${spent:.4f} of ${args.stop_usd:.2f}; record {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
