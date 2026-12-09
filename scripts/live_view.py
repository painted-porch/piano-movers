"""
Watch a batch of step 7 colony runs live in a browser, one column per vision setting.

Each column shows its lane's current seed: the whole board, a magnified window
that follows the load, the turn, state, spend and event counts, and the seeds
already finished. The page asks for fresh data every two seconds. The server
only reads the run folders, so it cannot disturb a run.

Usage
-----
    .venv/bin/python scripts/live_view.py [--root DIR] [--prefix haiku-] [--port 8793]

Then open http://127.0.0.1:8793/.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from step4_puzzle import CONDITIONS

from piano_movers.live import TurnLog, lanes, panel

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piano Movers Live</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E%3Crect x=%222%22 y=%227%22 width=%2212%22 height=%222%22 fill=%22%236b4f3a%22/%3E%3Crect x=%222%22 y=%223%22 width=%222%22 height=%2210%22 fill=%22%236b4f3a%22/%3E%3C/svg%3E">
<style>
:root{--bg:#fbfaf6;--ink:#222;--muted:#6b6b6b;--line:#e4dfd3;--floor:#f7f3ea;--wall:#333;--load:#6b4f3a;
--trail:#c9a227;--informed:#e67e22;--pulling:#2c6fbb;--holding:#9a9a9a;--good:#2e7d32;--warn:#b26a00}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 -apple-system,system-ui,sans-serif}
header{padding:14px 20px 4px}h1{font-size:18px;margin:0}header p{margin:2px 0 0;color:var(--muted)}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;padding:12px 20px}
.lane{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.top h2{font-size:16px;margin:0}.sees{color:var(--muted);font-size:12px}
.pill{font-size:12px;padding:2px 8px;border-radius:999px;background:#eef3fb;color:var(--pulling);white-space:nowrap}
.pill.solved{background:#e8f5e9;color:var(--good)}.pill.stopped{background:#fff4e0;color:var(--warn)}
.stats{display:grid;grid-template-columns:auto auto 1fr auto;gap:22px;margin:10px 0}
.stat b{display:block;font-size:16px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:11px}
.bar{height:4px;background:var(--line);border-radius:2px;margin-top:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--pulling)}
canvas{width:100%;display:block;border-radius:6px;background:var(--floor)}
.cap{color:var(--muted);font-size:12px;margin:8px 0 4px}
.done{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.chip{font-size:12px;border:1px solid var(--line);border-radius:6px;padding:3px 7px}
.chip.solved{border-color:#a5d6a7;background:#f1f8f1}
footer{display:flex;flex-wrap:wrap;gap:16px;padding:4px 20px 20px;color:var(--muted);font-size:12px}
footer i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
</style></head><body>
<header><h1>Piano movers, live</h1><p id="sub">Loading…</p></header>
<main id="lanes"></main>
<footer><span><i style="background:var(--informed)"></i>just arrived, knows the way</span>
<span><i style="background:var(--pulling)"></i>pulling</span><span><i style="background:var(--holding)"></i>holding on, not pulling</span>
<span><i style="background:var(--trail)"></i>path of the load</span>
<span>Ants drawn to scale (3 mm); in the simulation an ant takes up no space.</span></footer>
<script>
const SEES={grip:"each feels only its own grip",load:"each sees the whole load",board:"each sees the whole board"};
const STATE={a:"start chamber",b:"dead end",c:"long bar through slit 1",e:"upright in chamber 2","e'":"upright in chamber 2",
f:"short bar through slit 2",g:"long bar through slit 2",h:"through slit 2"};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function lane(id){let el=document.getElementById(id);if(el)return el;el=document.createElement("section");el.className="lane";el.id=id;
el.innerHTML=`<div class="top"><div><h2></h2><div class="sees"></div></div><span class="pill"></span></div>
<div class="stats"><div class="stat"><b class="turn"></b><span>turn</span><div class="bar"><i class="tb"></i></div></div>
<div class="stat"><b class="spent"></b><span>spent</span><div class="bar"><i class="sb"></i></div></div>
<div class="stat"><b class="state"></b><span class="statename">state</span></div><div class="stat"><b class="ants"></b><span>holding / pulling</span></div></div>
<canvas class="whole"></canvas><div class="cap ev"></div><canvas class="zoom"></canvas><div class="done"></div>`;
document.getElementById("lanes").appendChild(el);return el}
function draw(cv,sc,win){const dpr=devicePixelRatio||1,w=cv.clientWidth,[x0,x1,y0,y1]=win,h=Math.round(w*(y1-y0)/(x1-x0));
cv.style.height=h+"px";cv.width=w*dpr;cv.height=h*dpr;const g=cv.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);
const s=w/(x1-x0),X=x=>(x-x0)*s,Y=y=>h-(y-y0)*s;g.fillStyle=css("--floor");g.fillRect(0,0,w,h);
g.strokeStyle=css("--wall");g.lineWidth=1.5;g.beginPath();const [end,br]=sc.arena;g.moveTo(X(end),Y(0));g.lineTo(X(0),Y(0));g.lineTo(X(0),Y(br));g.lineTo(X(end),Y(br));g.stroke();
g.fillStyle=css("--wall");for(const [a,b,c,d] of sc.walls)g.fillRect(X(a),Y(d),(c-a)*s,(d-b)*s);
g.strokeStyle=css("--trail");g.lineWidth=1;g.beginPath();sc.trail.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke();
g.fillStyle=css("--load");for(const p of sc.load){g.beginPath();p.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.fill()}
for(const a of sc.ants){g.strokeStyle="#2b2b2b";g.lineWidth=0.6;for(const seg of a.lines){g.beginPath();seg.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke()}
g.fillStyle=css("--"+a.kind);g.lineWidth=0.3;for(const b of a.bodies){g.beginPath();b.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.closePath();g.fill();g.stroke()}}}
let last=null;addEventListener("resize",()=>last&&render(last));
async function tick(){try{const r=await fetch("state",{cache:"no-store"});last=await r.json();render(last)}catch(e){document.getElementById("sub").textContent="Waiting for data… "+e}}
function render(d){for(const p of d.panels)lane("lane-"+p.vision);
document.getElementById("sub").textContent=`${d.batch}: ${d.panels.length} lanes, updated ${new Date().toLocaleTimeString()}`;
for(const p of d.panels){const el=lane("lane-"+p.vision),sc=p.scene;el.querySelector("h2").textContent=`${p.vision[0].toUpperCase()+p.vision.slice(1)} vision, seed ${p.seed}`;
el.querySelector(".sees").textContent=`${SEES[p.vision]||""} · ${p.model}`;const pill=el.querySelector(".pill");
pill.textContent=p.status==="running"?(p.out?"out!":"running"):p.status;pill.className="pill "+(p.status==="solved"?"solved":p.status==="running"?"":"stopped");
el.querySelector(".turn").textContent=`${p.turn} / ${p.max_turns}`;el.querySelector(".tb").style.width=Math.min(100,100*p.turn/p.max_turns)+"%";
el.querySelector(".spent").textContent=`$${p.spent.toFixed(2)} / $${p.cap.toFixed(2)}`;el.querySelector(".sb").style.width=Math.min(100,100*p.spent/p.cap)+"%";
el.querySelector(".state").textContent=p.state||"?";el.querySelector(".statename").textContent=STATE[p.state]||"state";
el.querySelector(".ants").textContent=`${p.holding} / ${p.pulling}`;
el.querySelector(".ev").textContent=`So far: ${p.totals.arrived} arrived, ${p.totals.knocked} knocked off by a wall, ${p.totals.let_go} let go. Below: following the load, magnified.`;
const [end,br]=sc.arena;draw(el.querySelector(".whole"),sc,[-0.02*end,end,-0.03*br,1.03*br]);draw(el.querySelector(".zoom"),sc,sc.window);
el.querySelector(".done").innerHTML=p.finished.map(f=>`<span class="chip ${f.stopped_by==="solved"?"solved":""}">seed ${f.seed}: ${f.stopped_by==="solved"?"solved":f.stopped_by}, ${f.turns} turns, $${f.spent.toFixed(2)}</span>`).join("")}}
tick();setInterval(tick,2000);
</script></body></html>"""


def main() -> int:
    """Serve the live page and its data until stopped."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "marcus-experiments/piano-movers/step7")
    parser.add_argument("--prefix", default="haiku-")
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let other machines on the network watch")
    args = parser.parse_args()
    logs: dict[Path, TurnLog] = {}
    lock = threading.Lock()

    def state() -> dict[str, Any]:
        with lock:
            panels = []
            for runs in lanes(args.root, args.prefix).values():
                condition = json.loads((runs[-1] / "config.json").read_text())["condition"]
                board, load, _, _ = CONDITIONS[condition]
                panels.append(panel(runs, logs, board, load))
            return {"batch": args.prefix.rstrip("-") + " batch", "panels": panels}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/state"):
                body, kind = json.dumps(state()).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                body, kind = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: Any) -> None:
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"live view on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
