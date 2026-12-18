"""
Step 7: a colony carries the load through a private Marcus board, with AI ants or rule ants.

Same set-up as step 5 (a private kernel per run, every agent on its own MCP
session, one-second turns, each holding agent told only what its own grip
senses), with either ``--brain rule`` (the model ant's rule; free) or
``--brain model`` (each holding agent asks the model; spends money, up to
``--cap-usd``). With ``--rule-ants N`` a model colony is mixed: N of the
agents play the rule (or, with ``--rule-kind hold``, the rule with every pull
turned into holding on) and the rest ask the model; ``turns.jsonl`` then
names the places the rule agents hold each turn. The run stops when every part of the load is past the second
wall (the turn the paper's state h was first reached is also recorded), at
``--max-turns``, or when the next turn's calls could pass the cap.

What a run leaves in OUT_DIR:
``config.json`` every setting; ``turns.jsonl`` the load, its state, every
place's role and pulling angle, and the turn's arrivals, let-goes and
knock-offs, after each turn; ``calls.jsonl`` every board
call's timing; ``brain-calls.jsonl`` every model call (model brain only);
``results.json`` the outcome and the bill; ``data/`` the kernel's data directory,
with its logs for the run under ``data/logs/`` (a kernel older than release
0.4.0 wrote them into its checkout, and they were moved to ``kernel-logs/``).

Usage
-----
    .venv/bin/python scripts/step7_ai_run.py OUT_DIR --brain rule --checkout <pin> --server-python <python>
    .venv/bin/python scripts/step7_ai_run.py OUT_DIR --brain model --cap-usd 35 --checkout <pin> --server-python <python>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from marcus_toolkit import seed, server
from marcus_toolkit.client import MarcusMCPClient
from step4_puzzle import CONDITIONS

from piano_movers.ant_brain import system_prompt
from piano_movers.board import GRIP_REGISTRATION, GRIP_TYPE, MarcusBoard
from piano_movers.logs import stow_logs
from piano_movers.mixed import colony_agents, mixed_batch, no_pull
from piano_movers.model_ants import COLONY_WORDINGS, MODELS, THINKING, BudgetSpent, ModelAnts
from piano_movers.robust_probe import instructions
from piano_movers.rule_turns import dice_decide, rule_decide
from piano_movers.states import STATES, fully_out, path_length, state_arrays
from piano_movers.turns import TurnRunner
from piano_movers.world import Action, GripSense, World


def main() -> int:
    """Run one colony and write its record."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--brain", choices=("rule", "dice", "model"), required=True,
                        help="rule: the paper's model ant; dice: pure chance (dice_decide); model: ask the model")
    parser.add_argument("--cap-usd", type=float, default=0.0)
    parser.add_argument("--size", choices=("small", "large"), default="small")
    parser.add_argument("--agents", type=int, default=30)
    parser.add_argument("--max-turns", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--vision", choices=("grip", "load", "board"), default="grip")
    parser.add_argument("--progress-why", action="store_true",
                        help="send each ant's reason as report_task_progress's why (kernel contract 2.3.0 or later, "
                             "issue #1109); the reason is in the action mark's text either way")
    parser.add_argument("--wording", choices=COLONY_WORDINGS, default="original",
                        help="the instructions' wording: the step 7 original or a paraphrase of it (robustness C2)")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--thinking", choices=THINKING, default="default",
                        help="default: as shipped; disabled: answer without thinking; high: adaptive thinking at high effort")
    parser.add_argument("--model", choices=sorted(MODELS), default="claude-sonnet-5-5")
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--server-python", required=True)
    parser.add_argument("--rule-ants", type=int, default=0,
                        help="this many of the agents play the paper's rule instead of asking the model")
    parser.add_argument("--rule-kind", choices=("dice", "hold"), default="dice",
                        help="dice: the paper's rule; hold: the same rule with every pull turned into holding on")
    args = parser.parse_args()
    if args.brain == "model" and args.cap_usd <= 0:
        raise SystemExit("a model run needs --cap-usd")
    args.out.mkdir(parents=True, exist_ok=False)
    condition = f"{args.size}, with skirt"
    board_geom, load, params, r_av = CONDITIONS[condition]
    if not 0 <= args.rule_ants <= args.agents:
        raise SystemExit("--rule-ants must be between 0 and --agents")
    agents = colony_agents(args.agents, args.rule_ants)
    rule_set = {a for a in agents if a.startswith("rule-")}
    code = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    config = {"brain": args.brain, "model": args.model if args.brain == "model" else None, "price": MODELS[args.model],
              "max_tokens": args.max_tokens, "thinking": args.thinking, "cap_usd": args.cap_usd, "condition": condition, "agents": len(agents),
              "max_turns": args.max_turns, "seed": args.seed, "turn_seconds": 1.0, "piano_movers": code,
              "checkout": str(args.checkout), "vision": args.vision,
              "rule_ants": args.rule_ants, "rule_kind": args.rule_kind if args.rule_ants else None,
              "wording": args.wording,
              "instructions_sha256": hashlib.sha256(
                  (system_prompt(args.vision) if args.wording == "original" else instructions(args.vision, args.wording))
                  .encode()).hexdigest()}
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    key = os.environ.get("CLAUDE_API_KEY")
    for name in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(name)
    port = server.free_port()
    server.write_config(args.out / "config_marcus.json", port=port, project_name="piano-movers-colony",
                        sqlite_db_path=args.out / "data" / "kanban.db")
    srv = server.ServerUnderTest(args.checkout, args.out / "data", args.out / "config_marcus.json", port,
                                 args.out / "server.log", python=args.server_python)
    calls: list[dict[str, Any]] = []
    begun = time.time()
    stopped_by = "max turns"
    ants: ModelAnts | None = None
    result: dict[str, Any] = {}
    try:
        srv.start(wait_seconds=120)
        admin = MarcusMCPClient(srv.url, timeout=300)
        if not admin.connect():
            raise SystemExit(f"could not connect: {admin.last_error}")
        seeded = seed.seed_project(
            admin, name="piano-movers-colony", description="A T-shaped load to carry out of a three-room puzzle.",
            tasks=[{"name": "Grip 0: hold the load at place 0", "description": "Hold the load at place 0.",
                    "task_type": GRIP_TYPE, "inputs": {"place": 0}}],
            project_root=args.out / "project-root", task_type_registrations=GRIP_REGISTRATION)
        world_board = MarcusBoard(admin, seeded.project_id, log=calls.append)
        world_board.register("world", role="world")
        boards: dict[str, Any] = {}
        for agent in agents:
            client = MarcusMCPClient(srv.url, timeout=300)
            if not client.connect():
                raise SystemExit(f"{agent} could not connect: {client.last_error}")
            boards[agent] = MarcusBoard(client, seeded.project_id, log=calls.append,
                                        progress_why=args.progress_why)
            boards[agent].register(agent)
        world = World(load, params, seed=args.seed, board=board_geom,
                      start=(board_geom.slit1 / 2, board_geom.breadth / 2, 0.0))
        rng = np.random.default_rng(args.seed)

        play = dice_decide if args.brain == "dice" else rule_decide

        def rule(agent: str, sense: GripSense) -> Action:
            return play(sense, params, rng, 1.0)

        batch = None
        if args.brain == "model":
            import anthropic

            if not key:
                raise SystemExit("CLAUDE_API_KEY is not set")
            ants = ModelAnts(anthropic.Anthropic(api_key=key, timeout=120.0, max_retries=0), args.model, MODELS[args.model],
                             args.max_tokens, args.cap_usd, args.out / "brain-calls.jsonl", vision=args.vision,
                             thinking=args.thinking, wording=args.wording)
            asked = ants.decide_batch
            batch = mixed_batch(asked, rule_set, rule if args.rule_kind == "dice" else no_pull(rule)) if rule_set else asked
        runner = TurnRunner(world, world_board, agents, rule, seed=args.seed, agent_boards=boards, decide_batch=batch,
                            vision=args.vision)
        runner.opened.add(0)
        h = STATES.index("h")
        reached_h: int | None = None
        poses = []
        with (args.out / "turns.jsonl").open("w") as sink:
            for _ in range(args.max_turns):
                started = time.perf_counter()
                try:
                    runner.turn()
                except BudgetSpent as why:
                    stopped_by = f"spending cap: {why}"
                    break
                x, y, theta = world.pose()
                poses.append((x, y, theta))
                where = int(state_arrays(board_geom, load, np.array(x), np.array(y), np.array(theta)))
                sink.write(json.dumps({
                    "turn": runner.turn_number, "t": world.t, "x": x, "y": y, "theta": theta,
                    "state": STATES[where] if where >= 0 else None, "holders": len(world.holders),
                    "roles": world.colony.role.tolist(), "phi": world.colony.phi.tolist(),
                    "spent": ants.spent if ants else 0.0, "wall_seconds": round(time.perf_counter() - started, 3),
                    "events": runner.last_events,
                    "rule_places": sorted(g.place for a, g in runner.grips.items() if a in rule_set),
                }) + "\n")
                sink.flush()
                if where == h and reached_h is None:
                    reached_h = runner.turn_number
                if fully_out(board_geom, load, x, y, theta):
                    stopped_by = "solved"
                    break
        states: list[str] = []
        for line in (args.out / "turns.jsonl").read_text().splitlines():
            s = json.loads(line)["state"]
            if s and (not states or states[-1] != s):
                states.append(s)
        ms = np.array([c["ms"] for c in calls]) if calls else np.array([0.0])
        result = {
            "stopped_by": stopped_by, "solved": stopped_by == "solved", "turns": runner.turn_number,
            "paper_state_h_first_turn": reached_h, "solved_means": "every part of the load past the second wall",
            "simulated_seconds": world.t, "states_in_order": states,
            "path_dcor": path_length(np.array(poses), r_av, board_geom.d_cor) if len(poses) > 1 else 0.0,
            "decisions": runner.decisions, "unanswered": runner.unanswered,
            "model_calls": ants.calls if ants else 0, "spent_usd": round(ants.spent, 4) if ants else 0.0,
            "cap_usd": args.cap_usd, "board_calls": len(calls),
            "board_call_ms_median": float(np.median(ms)), "board_call_ms_p95": float(np.percentile(ms, 95)),
            "kernel_model_calls_in_log": srv.model_calls(), "wall_seconds": round(time.time() - begun, 1),
        }
    finally:
        srv.stop()
        stow_logs(args.checkout, args.out, since=begun)
        (args.out / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
        if ants is not None:
            (args.out / "spend.json").write_text(json.dumps({"spent_usd": ants.spent, "cap_usd": args.cap_usd,
                                                             "model_calls": ants.calls}))
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
