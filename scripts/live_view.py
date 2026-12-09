"""
Watch a batch of step 7 colony runs live in a browser, one column per vision setting.

Each column shows its lane's current seed: the whole board, a magnified window
that follows the load, the turn, state, spend and event counts, and the seeds
already finished. Below the columns is every run in the folder, from any
batch; clicking one (or a finished seed) replays it turn by turn. The page asks for fresh data every two seconds. The server
only reads the run folders, so it cannot disturb a run.

Usage
-----
    .venv/bin/python scripts/live_view.py [--root DIR] [--prefix haiku-] [--port 8793]

Then open http://127.0.0.1:8793/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from step4_puzzle import CONDITIONS

from piano_movers.live import TurnLog, catalogue, lanes, panel, view
from piano_movers.videos import Videos

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piano Movers Live</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E%3Crect x=%222%22 y=%227%22 width=%2212%22 height=%222%22 fill=%22%236b4f3a%22/%3E%3Crect x=%222%22 y=%223%22 width=%222%22 height=%2210%22 fill=%22%236b4f3a%22/%3E%3C/svg%3E">
<style>
:root{--bg:#fbfaf6;--card:#fff;--ink:#222;--muted:#6b6b6b;--line:#e4dfd3;--floor:#f7f3ea;--wall:#333;--load:#6b4f3a;
--trail:#c9a227;--informed:#e67e22;--rule:#8e44ad;--pulling:#2c6fbb;--holding:#9a9a9a;--good:#2e7d32;--warn:#b26a00;--hover:#f6f2e8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 -apple-system,system-ui,sans-serif}
header{padding:14px 20px 4px}h1{font-size:18px;margin:0}header p{margin:2px 0 0;color:var(--muted)}
h2{font-size:16px;margin:0}h3{font-size:15px;margin:22px 20px 8px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;padding:12px 20px}
.lane,#replay{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
#replay{margin:12px 20px 0;display:none}#replay.open{display:block}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.sees{color:var(--muted);font-size:12px}
.pill{font-size:12px;padding:2px 8px;border-radius:999px;background:#eef3fb;color:var(--pulling);white-space:nowrap}
.pill.solved{background:#e8f5e9;color:var(--good)}.pill.stopped{background:#fff4e0;color:var(--warn)}
.stats{display:grid;grid-template-columns:auto auto 1fr auto;gap:22px;margin:10px 0}
.stat b{display:block;font-size:16px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:11px}
.bar{height:4px;background:var(--line);border-radius:2px;margin-top:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--pulling)}
canvas{width:100%;display:block;border-radius:6px;background:var(--floor)}
.cap{color:var(--muted);font-size:12px;margin:8px 0 4px}
.done{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
button{font:inherit;color:inherit;cursor:pointer}
.chip{font-size:12px;border:1px solid var(--line);border-radius:6px;padding:3px 7px;background:var(--card)}
.chip:hover{background:var(--hover)}.chip.solved{border-color:#a5d6a7;background:#f1f8f1}
.controls{display:flex;align-items:center;gap:10px;margin:10px 0}
.controls input[type=range]{flex:1}
.controls button,.controls select{font-size:13px;border:1px solid var(--line);border-radius:6px;padding:4px 10px;background:var(--card)}
.close{border:1px solid var(--line);border-radius:6px;padding:3px 10px;background:var(--card);font-size:13px;cursor:pointer}.close:disabled{cursor:progress;color:var(--muted)}
.views{display:grid;grid-template-columns:2fr 1fr;gap:12px;align-items:start}
@media (max-width:760px){.views{grid-template-columns:1fr}}
.tablewrap{padding:0 20px;overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:500;font-size:12px}
td.num,th.num{text-align:right}th[data-key]{padding:0}th[data-key] button{all:unset;cursor:pointer;display:block;padding:6px 10px;width:100%;box-sizing:border-box}th.num[data-key] button{text-align:right}th[data-key] button:hover{color:var(--ink,#222)}th[data-key] button:focus-visible{outline:2px solid var(--pulling);outline-offset:-2px}th[aria-sort] button{color:var(--ink,#222);font-weight:600}tbody tr{cursor:pointer}tbody tr:hover{background:var(--hover)}tbody tr.on{background:#eef3fb}
td .link{border:0;background:none;padding:0;color:var(--pulling);text-decoration:underline}
.ok{color:var(--good)}.bad{color:var(--warn)}.live{color:var(--pulling)}
footer{display:flex;flex-wrap:wrap;gap:16px;padding:16px 20px 20px;color:var(--muted);font-size:12px}
footer i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
</style></head><body>
<header><h1>Piano movers, live</h1><p id="sub">Loading…</p></header>
<section id="replay"><div class="top"><div><h2 class="title"></h2><div class="sees"></div></div>
<div><span class="pill"></span> <button class="close" id="video" title="Download this run as an MP4 video, drawn from its record (made the first time it is asked for, in a minute or two)">Download video</button> <button class="close" id="close">Back to live</button></div></div>
<div class="controls"><button id="play">Play</button><input id="slider" type="range" min="1" value="1" aria-label="turn">
<select id="speed" aria-label="speed"><option value="1">1 turn a step</option><option value="5" selected>5 turns a step</option><option value="20">20 turns a step</option></select></div>
<div class="stats"></div><div class="views"><div><canvas class="whole"></canvas><div class="cap ev"></div></div><div><canvas class="zoom"></canvas><div class="cap">Following the load, magnified.</div></div></div></section>
<main id="lanes"></main>
<h3>Every run</h3><p class="sees" style="margin:-4px 20px 8px">Click a run to replay it from the first turn. Click a column heading to sort by it; click again to reverse. Newest first until you sort.</p>
<div class="tablewrap"><table><thead><tr><th data-key="run">Run</th><th data-key="brain">Ants driven by</th><th data-key="vision">Vision</th><th class="num" data-key="seed">Seed</th><th data-key="status">Outcome</th>
<th class="num" data-key="turns">Turns</th><th class="num" data-key="spent">Spent</th><th class="num" data-key="path" title="How far the load travelled, sliding and turning, counted in widths of the second chamber (the paper's Eq. 2). Shorter means a more direct route.">Path (chamber widths)</th></tr></thead><tbody id="runs"></tbody></table></div>
<footer><span><i style="background:var(--informed)"></i>just arrived, knows the way</span>
<span><i style="background:var(--pulling)"></i>pulling</span><span><i style="background:var(--holding)"></i>holding on, not pulling</span>
<span><i style="background:var(--rule)"></i>extra ant that is not AI (rolls dice, or only holds on)</span>
<span><i style="background:var(--trail)"></i>path of the load</span>
<span>Ants drawn to scale (3 mm); in the simulation an ant takes up no space.</span></footer>
<script>
const SEES={none:"they read no view",grip:"each feels only its own grip",load:"each sees the whole load",board:"each sees the whole board"};
const STATE={a:"start chamber",b:"dead end",c:"long bar through slit 1",e:"upright in chamber 2","e'":"upright in chamber 2",
f:"short bar through slit 2",g:"long bar through slit 2",h:"through slit 2"};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const sees=v=>v?(SEES[v]||v):"vision not set (run made before the setting existed)";
const cap=s=>s?s[0].toUpperCase()+s.slice(1):"";
const kind=s=>s==="solved"?"ok":s==="running"?"live":"bad";
const STATS=`<div class="stat"><b class="turn"></b><span>turn</span><div class="bar"><i class="tb"></i></div></div>
<div class="stat"><b class="spent"></b><span>spent</span><div class="bar"><i class="sb"></i></div></div>
<div class="stat"><b class="state"></b><span class="statename">state</span></div><div class="stat"><b class="ants"></b><span>holding / pulling</span></div>`;
document.querySelector("#replay .stats").innerHTML=STATS;
function lane(id){let el=document.getElementById(id);if(el)return el;el=document.createElement("section");el.className="lane";el.id=id;
el.innerHTML=`<div class="top"><div><h2></h2><div class="sees"></div></div><span class="pill"></span></div><div class="stats">${STATS}</div>
<canvas class="whole"></canvas><div class="cap ev"></div><canvas class="zoom"></canvas><div class="done"></div>`;
el.querySelector(".done").addEventListener("click",e=>{const b=e.target.closest("[data-run]");if(b)openReplay(b.dataset.run,1)});
document.getElementById("lanes").appendChild(el);return el}
function draw(cv,sc,win){const dpr=devicePixelRatio||1,w=cv.clientWidth,[x0,x1,y0,y1]=win,h=Math.round(w*(y1-y0)/(x1-x0));
if(!w)return;cv.style.height=h+"px";cv.width=w*dpr;cv.height=h*dpr;const g=cv.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);
const s=w/(x1-x0),X=x=>(x-x0)*s,Y=y=>h-(y-y0)*s;g.fillStyle=css("--floor");g.fillRect(0,0,w,h);
g.strokeStyle=css("--wall");g.lineWidth=1.5;g.beginPath();const [end,br]=sc.arena;g.moveTo(X(end),Y(0));g.lineTo(X(0),Y(0));g.lineTo(X(0),Y(br));g.lineTo(X(end),Y(br));g.stroke();
g.fillStyle=css("--wall");for(const [a,b,c,d] of sc.walls)g.fillRect(X(a),Y(d),(c-a)*s,(d-b)*s);
g.strokeStyle=css("--trail");g.lineWidth=1;g.beginPath();sc.trail.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke();
g.fillStyle=css("--load");for(const p of sc.load){g.beginPath();p.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.fill()}
for(const a of sc.ants){g.strokeStyle="#2b2b2b";g.lineWidth=0.6;for(const seg of a.lines){g.beginPath();seg.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke()}
g.fillStyle=css("--"+a.kind);g.lineWidth=0.3;for(const b of a.bodies){g.beginPath();b.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.closePath();g.fill();g.stroke()}}}
function fill(el,p,turns){const sc=p.scene,pill=el.querySelector(".pill");
pill.textContent=p.status==="running"?(p.out?"out!":"running"):p.status;pill.className="pill "+(p.status==="solved"?"solved":p.status==="running"?"":"stopped");
const most=turns||p.max_turns;el.querySelector(".turn").textContent=`${p.turn} / ${most}`;el.querySelector(".tb").style.width=Math.min(100,100*p.turn/most)+"%";
el.querySelector(".spent").textContent=p.cap?`$${p.spent.toFixed(2)} / $${p.cap.toFixed(2)}`:`$${p.spent.toFixed(2)}`;el.querySelector(".sb").style.width=p.cap?Math.min(100,100*p.spent/p.cap)+"%":"0";
el.querySelector(".state").textContent=p.state||"?";el.querySelector(".statename").textContent=STATE[p.state]||"state";
el.querySelector(".ants").textContent=`${p.holding} / ${p.pulling}`;
el.querySelector(".ev").textContent=p.totals?`So far: ${p.totals.arrived} arrived, ${p.totals.knocked} knocked off by a wall, ${p.totals.let_go} let go.`:"This run was made before arrivals and let-gos were recorded.";
const [end,br]=sc.arena;draw(el.querySelector(".whole"),sc,[-0.02*end,end,-0.03*br,1.03*br]);draw(el.querySelector(".zoom"),sc,sc.window)}
let last=null,frame=null;addEventListener("resize",()=>{last&&render(last);frame&&fill(R,frame,frame.turns)});
async function tick(){try{const r=await fetch("state",{cache:"no-store"});last=await r.json();render(last)}catch(e){document.getElementById("sub").textContent="Waiting for data… "+e}}
function render(d){for(const p of d.panels)lane("lane-"+p.lane);
document.getElementById("sub").textContent=`${d.panels.length} running settings, updated ${new Date().toLocaleTimeString()}`;
for(const p of d.panels){const el=lane("lane-"+p.lane);
el.querySelector("h2").textContent=`${p.vision==="none"?p.brain.split(" (")[0].replace(/^./,c=>c.toUpperCase()):cap(p.vision)+" vision"}${p.extra?", "+p.extra:""}${p.scale?", "+p.scale:""}, seed ${p.seed}`;el.querySelector(".sees").textContent=`${sees(p.vision)} · ${p.brain.split(", plus")[0]}`;
fill(el,p);el.querySelector(".ev").textContent+=" Below: following the load, magnified.";
el.querySelector(".done").innerHTML=p.finished.map(f=>`<button class="chip ${f.stopped_by==="solved"?"solved":""}" data-run="${f.run}" title="Replay seed ${f.seed}">seed ${f.seed}: ${f.stopped_by}, ${f.turns} turns, $${f.spent.toFixed(2)} ▸</button>`).join("")}
table(d.runs)}
let sortKey=null,sortDir=1;
const sortVal=(r,k)=>k==="vision"?(r.vision||""):k==="path"?(r.path==null?Infinity:r.path):r[k];
function table(runs){const rows=sortKey?[...runs].sort((a,b)=>{const x=sortVal(a,sortKey),y=sortVal(b,sortKey);
return (typeof x==="number"&&typeof y==="number"?x-y:String(x).localeCompare(String(y),undefined,{numeric:true}))*sortDir}):runs;
document.querySelectorAll("th[data-key]").forEach(th=>{if(th.dataset.key===sortKey)th.setAttribute("aria-sort",sortDir>0?"ascending":"descending");else th.removeAttribute("aria-sort");
th.querySelector(".arrow").textContent=th.dataset.key===sortKey?(sortDir>0?" ▲":" ▼"):""});
document.getElementById("runs").innerHTML=rows.map(r=>`<tr data-run="${r.run}" class="${frame&&frame.run===r.run?"on":""}"><td><button class="link">${r.run}</button></td><td>${r.brain}${r.scale?", "+r.scale:""}</td><td>${r.vision||"not set"}</td>
<td class="num">${r.seed}</td><td class="${kind(r.status)}">${r.status}</td><td class="num">${r.turns}</td><td class="num">$${r.spent.toFixed(2)}</td><td class="num">${r.path==null?"":r.path.toFixed(1)}</td></tr>`).join("")}
document.querySelectorAll("th[data-key]").forEach(th=>{const b=document.createElement("button");b.type="button";b.innerHTML=th.innerHTML+'<span class="arrow"></span>';th.textContent="";th.appendChild(b);
b.onclick=()=>{const k=th.dataset.key;if(sortKey===k)sortDir=-sortDir;else{sortKey=k;sortDir=1}last&&table(last.runs)}});
document.getElementById("runs").addEventListener("click",e=>{const tr=e.target.closest("tr[data-run]");if(tr){openReplay(tr.dataset.run,1);scrollTo({top:0,behavior:"smooth"})}});
const R=document.getElementById("replay"),slider=document.getElementById("slider"),playBtn=document.getElementById("play");
let playing=false,want=null,busy=false;
async function show(name,turn){want={name,turn};if(busy)return;busy=true;
while(want){const w=want;want=null;try{const r=await fetch(`frame?run=${encodeURIComponent(w.name)}&turn=${w.turn}`,{cache:"no-store"});if(!r.ok)throw new Error(r.status);frame=await r.json()}catch(e){R.querySelector(".sees").textContent="Could not load that run: "+e;break}
R.querySelector(".title").textContent=`${frame.run}: ${frame.vision==="none"?"no model":frame.vision?cap(frame.vision)+" vision":"vision not set"}, seed ${frame.seed}`;
R.querySelector(".sees").textContent=`${sees(frame.vision)} · ${frame.brain}`;slider.max=frame.turns;slider.value=frame.turn;fill(R,frame,frame.turns);
history.replaceState(null,"",`#replay=${frame.run}&turn=${frame.turn}`)}busy=false}
const vbtn=document.getElementById("video");
async function getVideo(){if(!frame)return;const name=frame.run,q=`run=${encodeURIComponent(name)}`,t0=Date.now();vbtn.disabled=true;
for(;;){let s;try{s=(await (await fetch(`video?${q}`,{cache:"no-store"})).json()).status}catch(e){s="failed"}
if(!frame||frame.run!==name)break;
if(s==="ready"){const a=document.createElement("a");a.href=`video.mp4?${q}`;a.download=`${name}.mp4`;document.body.appendChild(a);a.click();a.remove();vbtn.textContent="Download video";break}
if(s==="unfinished"){vbtn.textContent="Video when the run ends";break}
if(s!=="rendering"){vbtn.textContent="Video failed; try again";break}
vbtn.textContent=`Making the video… ${Math.round((Date.now()-t0)/1000)} s`;await new Promise(r=>setTimeout(r,2000))}
vbtn.disabled=false}
vbtn.onclick=getVideo;
function openReplay(name,turn){R.classList.add("open");vbtn.textContent="Download video";vbtn.disabled=false;stop();show(name,turn);document.querySelectorAll("#runs tr").forEach(t=>t.classList.toggle("on",t.dataset.run===name))}
function stop(){playing=false;playBtn.textContent="Play"}
async function play(){playing=true;playBtn.textContent="Pause";if(frame&&frame.turn>=frame.turns)await show(frame.run,1);
while(playing&&frame){const next=Math.min(frame.turns,frame.turn+Number(document.getElementById("speed").value));await show(frame.run,next);
if(next>=frame.turns){stop();break}await new Promise(r=>setTimeout(r,100))}}
playBtn.onclick=()=>playing?stop():play();
slider.oninput=()=>{stop();frame&&show(frame.run,Number(slider.value))};
document.getElementById("close").onclick=()=>{stop();R.classList.remove("open");frame=null;history.replaceState(null,"",location.pathname);document.querySelectorAll("#runs tr.on").forEach(t=>t.classList.remove("on"))};
const h=new URLSearchParams(location.hash.slice(1));if(h.get("replay"))openReplay(h.get("replay"),Number(h.get("turn"))||1);
tick();setInterval(tick,2000);
</script></body></html>"""


def main() -> int:
    """Serve the live page and its data until stopped."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, action="append",
                        help="a folder of run folders; repeat for more (default: step7 to step11)")
    parser.add_argument("--prefix", action="append", help="runs shown live; repeat for more (default: haiku-, mix-, base-, think-)")
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let other machines on the network watch")
    args = parser.parse_args()
    base = Path.home() / "marcus-experiments/piano-movers"
    roots: list[Path] = args.root or [base / "step7", base / "step8", base / "step9", base / "step10", base / "step11"]
    prefixes: list[str] = args.prefix or ["haiku-", "mix-", "base-", "think-"]
    logs: dict[Path, TurnLog] = {}
    lock = threading.Lock()

    def puzzle(run: Path) -> tuple[Any, Any]:
        board, load, _, _ = CONDITIONS[json.loads((run / "config.json").read_text())["condition"]]
        return board, load

    def state() -> dict[str, Any]:
        with lock:
            now = time.time()
            panels = [panel(runs, logs, *puzzle(runs[-1]), now) for runs in lanes(roots, prefixes).values()]
            return {"panels": panels, "runs": catalogue(roots, logs, now)}

    def find(query: dict[str, list[str]]) -> Path | None:
        name = query.get("run", [""])[0]
        if not name or "/" in name or name.startswith("."):
            return None
        return next((root / name for root in roots if (root / name / "turns.jsonl").exists()), None)

    def render(run: Path, out: Path) -> None:
        script = Path(__file__).resolve().parent / "step7_video.py"
        subprocess.run([sys.executable, str(script), str(run), "--out", str(out)], check=True, capture_output=True,
                       cwd=script.parent.parent)

    videos = Videos(base / "videos", render)

    def frame(query: dict[str, list[str]]) -> dict[str, Any] | None:
        run = find(query)
        if run is None:
            return None
        with lock:
            rows = logs.setdefault(run, TurnLog(run / "turns.jsonl")).refresh()
            if not rows:
                return None
            turn = min(max(int(query.get("turn", ["1"])[0] or 1), 1), len(rows))
            return {**view(run, rows[:turn], *puzzle(run), time.time()), "turns": len(rows)}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/state":
                body, kind = json.dumps(state()).encode(), "application/json"
            elif url.path == "/frame":
                found = frame(parse_qs(url.query))
                if found is None:
                    self.send_error(404)
                    return
                body, kind = json.dumps(found).encode(), "application/json"
            elif url.path == "/video":
                run = find(parse_qs(url.query))
                if run is None:
                    self.send_error(404)
                    return
                body, kind = json.dumps({"status": videos.request(run)}).encode(), "application/json"
            elif url.path == "/video.mp4":
                run = find(parse_qs(url.query))
                if run is None or videos.request(run) != "ready":
                    self.send_error(404)
                    return
                body, kind = videos.path(run).read_bytes(), "video/mp4"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Disposition", f'attachment; filename="{run.name}.mp4"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            elif url.path in ("/", "/index.html"):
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
