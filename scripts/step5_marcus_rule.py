"""
Step 5: the model's rule ants carrying the load through a real Marcus board (free; no AI).

A private Marcus server is started for this run alone (its own port and data
directory, model switched off, every provider key stripped), seeded with one
grip card, and the world and every agent connect to it on their own sessions.
The rule ants play through :class:`piano_movers.turns.TurnRunner` with
:class:`piano_movers.board.MarcusBoard`. It measures what the AI runs will need
priced and timed: decisions per simulated second, board calls per turn, and
how the board's reply times grow as marks pile up.

Usage
-----
    .venv/bin/python scripts/step5_marcus_rule.py OUT_DIR --size small --turns 300 \\
        --checkout ~/dev/marcus-worktrees/termite-kernel-pin --server-python <python with Marcus's deps>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from marcus_toolkit import seed, server
from marcus_toolkit.client import MarcusMCPClient
from step4_puzzle import CONDITIONS

from piano_movers.board import GRIP_REGISTRATION, GRIP_TYPE, MarcusBoard
from piano_movers.logs import stow_logs
from piano_movers.rule_turns import rule_decide
from piano_movers.states import STATES, state_arrays
from piano_movers.turns import TurnRunner
from piano_movers.world import Action, GripSense, World


def main() -> int:
    """Run the rule ants on a private kernel and write results.json and calls.jsonl."""
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", choices=("small", "large"), default="small")
    parser.add_argument("--agents", type=int, default=0, help="agents available; default twice the places")
    parser.add_argument("--turns", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--server-python", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    condition = f"{args.size}, with skirt"
    board_geom, load, params, _ = CONDITIONS[condition]
    agents = [f"ant-{i:03d}" for i in range(args.agents or 2 * params.n_max)]
    port = server.free_port()
    data_dir = args.out / "data"
    config = args.out / "config_marcus.json"
    server.write_config(config, port=port, project_name="piano-movers-rule-ants", sqlite_db_path=data_dir / "kanban.db")
    for key in [k for k in os.environ if k.endswith("_API_KEY")]:
        os.environ.pop(key)
    srv = server.ServerUnderTest(args.checkout, data_dir, config, port, args.out / "server.log",
                                 python=args.server_python)
    calls: list[dict[str, Any]] = []
    begun = time.time()
    result: dict[str, Any] = {}
    try:
        srv.start(wait_seconds=120)
        admin = MarcusMCPClient(srv.url, timeout=300)
        if not admin.connect():
            raise SystemExit(f"could not connect: {admin.last_error}")
        seeded = seed.seed_project(
            admin, name="piano-movers-rule-ants",
            description="A T-shaped load to carry out of a three-room puzzle.",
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
            board = MarcusBoard(client, seeded.project_id, log=calls.append)
            board.register(agent)
            boards[agent] = board
        world = World(load, params, seed=args.seed, board=board_geom,
                      start=(board_geom.slit1 / 2, board_geom.breadth / 2, 0.0))
        rng = np.random.default_rng(args.seed)

        def decide(agent: str, sense: GripSense) -> Action:
            return rule_decide(sense, params, rng, 1.0)

        runner = TurnRunner(world, world_board, agents, decide, seed=args.seed, agent_boards=boards)
        runner.opened.add(0)
        per_turn = []
        h = STATES.index("h")
        for _ in range(args.turns):
            before, started = len(calls), time.perf_counter()
            runner.turn()
            x, y, theta = world.pose()
            where = int(state_arrays(board_geom, load, np.array(x), np.array(y), np.array(theta)))
            per_turn.append({"turn": runner.turn_number, "calls": len(calls) - before,
                             "seconds": round(time.perf_counter() - started, 3), "holders": len(world.holders),
                             "state": STATES[where] if where >= 0 else None})
            if where == h:
                break
        ms = np.array([c["ms"] for c in calls])
        tenth = max(1, len(per_turn) // 10)
        result = {
            "size": args.size, "agents": len(agents), "turns": len(per_turn), "decisions": runner.decisions,
            "decisions_per_turn": runner.decisions / max(1, len(per_turn)),
            "board_calls": len(calls), "failed_calls": sum(not c["ok"] for c in calls),
            "call_ms_median": float(np.median(ms)), "call_ms_p95": float(np.percentile(ms, 95)),
            "turn_seconds_first_tenth": float(np.mean([t["seconds"] for t in per_turn[:tenth]])),
            "turn_seconds_last_tenth": float(np.mean([t["seconds"] for t in per_turn[-tenth:]])),
            "solved": bool(per_turn and per_turn[-1]["state"] == "h"),
            "states_visited": sorted({t["state"] for t in per_turn if t["state"]}),
            "mean_holders": float(np.mean([t["holders"] for t in per_turn])),
            "model_calls_in_server_log": srv.model_calls(),
            "wall_seconds": round(time.time() - begun, 1),
        }
        (args.out / "turns.json").write_text(json.dumps(per_turn))
    finally:
        srv.stop()
        stow_logs(args.checkout, args.out, since=begun)
        (args.out / "calls.jsonl").write_text("\n".join(json.dumps(c) for c in calls))
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
