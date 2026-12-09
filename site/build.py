"""
Build the draft pages of the piano-movers story from the run records.

Usage, from the repository root::

    .venv/bin/python site/build.py

It writes ``site/piano-movers/``: a draft story (``index.html``) whose
sections still waiting on results say so, the shared stylesheet, and one
self-contained replay page per run shown. Every replay is drawn from the run's
own ``turns.jsonl`` by :func:`piano_movers.replay.replay_data`.

Nothing here publishes anything. The folder is meant to be copied to the
``gh-pages`` branch of ``painted-porch/marcus`` by hand, and only on Larry's go.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))

from step4_puzzle import CONDITIONS

from piano_movers.replay import replay_data

OUT = HERE / "piano-movers"
RUNS = Path.home() / "marcus-experiments/piano-movers"
FONTS = ("https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;"
         "0,6..72,500;0,6..72,600;1,6..72,400;1,6..72,500&family=Courier+Prime:wght@400;700"
         "&display=swap")

#: The runs shown, by replay file stem. Where a set of runs exists, the middle one by turns is shown, not the best.
REPLAYS: dict[str, dict[str, str]] = {
    "rule": {
        "record": "step7/rule-check",
        "aria": "A replay of a real run. Thirty ants that follow the ants' own rule, a dice roll and no model,"
                " carry a T-shaped load out of the maze.",
    },
    "grip": {
        "record": "step7/haiku-grip-seed5",
        "aria": "A replay of a real run. Thirty AI ants asking Claude Haiku 5.5, each feeling only its own grip,"
                " carry the load into a dead end several times, back it out, and carry it through both openings.",
    },
    "load-stuck": {
        "record": "step7/haiku-load-seed1",
        "aria": "A replay of a real run. Thirty AI ants asking Claude Haiku 5.5, each able to see the whole load,"
                " push it into the dead end and mostly hold still there until the run's money runs out.",
    },
    "dice-load": {
        "record": "step8/mix-dice-load-seed1",
        "aria": "A replay of a real run. Twenty-seven AI ants with whole-load vision and three ants that roll dice"
                " carry the load out of the dead end and through both openings.",
    },
}

REPLAY_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="__FONTS__">
<style>
html,body{margin:0;height:100%;overflow:hidden;background:transparent;}
canvas{position:absolute;inset:0;display:block;width:100%;height:100%;}
.strip{position:absolute;left:0;right:0;top:0;display:flex;justify-content:space-between;
  align-items:center;gap:10px;padding:7px 10px 0;font-family:'Courier Prime','Courier New',monospace;
  font-size:12.5px;line-height:1.2;color:#584d39;}
#replay-time{font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
#replay-toggle{font:inherit;color:#201c16;background:rgba(240,239,232,.9);border:1px solid rgba(32,28,22,.48);
  border-radius:3px;padding:3px 9px 2px;cursor:pointer;flex:none;}
#replay-toggle:hover{border-color:#201c16;}
#replay-toggle:focus-visible{outline:2px solid #201c16;outline-offset:2px;}
</style>
<canvas id="replay" role="img" aria-label="__ARIA__"></canvas>
<div class="strip"><output id="replay-time"></output>
<button type="button" id="replay-toggle" aria-pressed="true">Pause</button></div>
<script>
const D=__DATA__,META=__META__;
const COL={floor:"#f0efe8",wall:"#201c16",load:"#6b4f2a",trail:"rgba(138,90,22,.5)",leg:"#2b261e",
  holding:"#8f887a",informed:"#c27c1a",pulling:"#9c2b25",rule:"#3f5225"};
const NAMES={a:"start chamber",b:"dead end",c:"long bar through the first opening",e:"upright between the walls",
  "e'":"upright between the walls",f:"short bar through the second opening",g:"long bar through the second opening",
  h:"through the second opening"};
const SPEED=15,PAUSE_AT_END=3;
const cv=document.getElementById("replay"),out=document.getElementById("replay-time"),btn=document.getElementById("replay-toggle");
const n=D.frames.length,still=matchMedia("(prefers-reduced-motion: reduce)").matches;
let i=still?n-1:0,playing=!still,acc=0,last=0,wait=0,drawn=-1;
function setPlaying(p){playing=p;btn.textContent=p?"Pause":"Play";btn.setAttribute("aria-pressed",String(p));last=0}
setPlaying(playing);
btn.addEventListener("click",()=>{if(!playing&&i>=n-1){i=0;wait=0}setPlaying(!playing)});
function draw(){
  const dpr=devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;if(!W||!H)return;
  cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);const g=cv.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);
  const [end,br]=D.arena,top=30,pad=0.03*end,x0=-pad,x1=end+pad,y0=-pad,y1=br+pad;
  const s=Math.min(W/(x1-x0),(H-top)/(y1-y0)),ox=(W-(x1-x0)*s)/2,oy=top+((H-top)-(y1-y0)*s)/2;
  const X=x=>ox+(x-x0)*s,Y=y=>oy+(y1-y)*s;
  g.clearRect(0,0,W,H);g.fillStyle=COL.floor;g.fillRect(X(0),Y(br),end*s,br*s);
  g.strokeStyle=COL.wall;g.lineWidth=1.5;g.beginPath();g.moveTo(X(end),Y(0));g.lineTo(X(0),Y(0));g.lineTo(X(0),Y(br));g.lineTo(X(end),Y(br));g.stroke();
  g.fillStyle=COL.wall;for(const [a,b,c,d] of D.walls)g.fillRect(X(a),Y(d),(c-a)*s,(d-b)*s);
  g.strokeStyle=COL.trail;g.lineWidth=1;g.beginPath();for(let k=0;k<=i;k++){const f=D.frames[k];k?g.lineTo(X(f[0]),Y(f[1])):g.moveTo(X(f[0]),Y(f[1]))}g.stroke();
  const [fx,fy,th,st,ants]=D.frames[i],c=Math.cos(th),sn=Math.sin(th);
  const place=(px,py)=>[fx+px*c-py*sn,fy+px*sn+py*c];
  g.fillStyle=COL.load;for(const poly of D.load){g.beginPath();poly.forEach(([px,py],k)=>{const [wx,wy]=place(px,py);k?g.lineTo(X(wx),Y(wy)):g.moveTo(X(wx),Y(wy))});g.closePath();g.fill()}
  for(const [p,kind,pull] of ants){const [sx,sy,na]=D.sites[p],[ax,ay]=place(sx,sy),a=na+th+pull,ca=Math.cos(a),sa=Math.sin(a);
    const at=([px,py])=>[X(ax+px*ca-py*sa),Y(ay+px*sa+py*ca)];
    g.strokeStyle=COL.leg;g.lineWidth=0.6;for(const seg of D.ant.lines){g.beginPath();seg.forEach((q,k)=>{const [u,v]=at(q);k?g.lineTo(u,v):g.moveTo(u,v)});g.stroke()}
    g.fillStyle=COL[D.kinds[kind]];for(const b of D.ant.bodies){g.beginPath();b.forEach((q,k)=>{const [u,v]=at(q);k?g.lineTo(u,v):g.moveTo(u,v)});g.closePath();g.fill()}}
  const where=st>=0?NAMES[D.states[st]]:"between states";
  out.textContent=`Turn ${i+1} of ${n} · ${where}`+(i>=n-1?` · ${META.ending}`:"");drawn=i}
function tick(ts){
  if(playing){if(!last)last=ts;const dt=Math.min(0.25,(ts-last)/1000);last=ts;
    if(i>=n-1){wait+=dt;if(wait>=PAUSE_AT_END){i=0;wait=0;acc=0}}
    else{acc+=dt*SPEED;while(acc>=1&&i<n-1){i++;acc-=1}}}
  if(i!==drawn)draw();requestAnimationFrame(tick)}
addEventListener("resize",draw);draw();requestAnimationFrame(tick);
</script>
</html>
"""

STORY = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<title>Piano Movers (draft)</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 16 16%22%3E%3Crect x=%222%22 y=%227%22 width=%2212%22 height=%222%22 fill=%22%236b4f2a%22/%3E%3Crect x=%222%22 y=%223%22 width=%222%22 height=%2210%22 fill=%22%236b4f2a%22/%3E%3C/svg%3E">
<meta name="description" content="DRAFT, not for publication. AI ants carry a T-shaped load through a maze, coordinating only through a shared board.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="__FONTS__">
<link rel="stylesheet" href="otr.css">
<style>
  body{margin:0;background:var(--bg);color:var(--body);font-family:var(--sans);font-size:19px;line-height:1.55;}
  main{max-width:760px;margin:0 auto;padding:28px 16px 80px;}
  h1{font-size:clamp(30px,5vw,44px);line-height:1.12;color:var(--ink);font-weight:600;margin:18px 0 14px;}
  h2{font-size:26px;line-height:1.2;color:var(--ink);font-weight:600;margin:46px 0 10px;}
  p{margin:0 0 14px;}
  .draft{font-family:var(--mono);font-size:14px;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:0 0 18px;background:var(--panel);}
  .pending{font-family:var(--mono);font-size:14px;color:var(--amber);border:1px dashed var(--amber);padding:9px 12px;margin:12px 0 16px;background:var(--panel);}
  figure{margin:18px 0 22px;}
  .frame{position:relative;width:100%;aspect-ratio:16/8.2;background:var(--panel);border:1px solid var(--edge);}
  .frame iframe{position:absolute;inset:0;width:100%;height:100%;border:0;}
  figcaption{font-family:var(--mono);font-size:13.5px;color:var(--mute);margin-top:7px;line-height:1.45;}
  .key{display:flex;flex-wrap:wrap;gap:6px 16px;font-family:var(--mono);font-size:13px;color:var(--mute);margin-top:6px;}
  .key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px;}
</style>
</head>
<body>
<main>
<p class="draft">DRAFT. Not for publication. Sections marked "waiting" depend on runs still going. Built __BUILT__ from piano-movers __COMMIT__.</p>
<h1>Ants carry furniture through a maze without a word. Can AI agents?</h1>
<p class="pending">Headline, opening and share card: to write once the dice-ant and hold-only runs are in.</p>

<h2>The puzzle</h2>
<p class="pending">To write: what Dreyer et al. (PNAS 2025) built, ants against people, the dead end, and the board the agents share instead of talking.</p>
<figure><div class="frame"><iframe src="replay/rule.html" title="Replay: thirty ants following the ants' own rule" loading="lazy" scrolling="no"></iframe></div>
<figcaption>__CAP_rule__</figcaption>__KEY__</figure>

<h2>AI ants that feel only their own grip get the load out</h2>
<figure><div class="frame"><iframe src="replay/grip.html" title="Replay: AI ants that feel only their grip" loading="lazy" scrolling="no"></iframe></div>
<figcaption>__CAP_grip__</figcaption></figure>
<p class="pending">To write: 5 of 5 solved with Claude Haiku 5.5 (M-0071).</p>

<h2>Let them see more, and they jam</h2>
<figure><div class="frame"><iframe src="replay/load-stuck.html" title="Replay: AI ants that see the whole load" loading="lazy" scrolling="no"></iframe></div>
<figcaption>__CAP_load-stuck__</figcaption></figure>
<p class="pending">To write: the ants wait for someone else to move it ("I'll hold for now and watch for any movement or tug"), M-0073.</p>

<h2>Smarter brains push harder, the wrong way</h2>
<p class="pending">To write, with a chart: the dead-end answers scored in the simulator (M-0079, M-0081). Opus 5.5 and Fable 5.2 push the load deeper; "pull toward the nest" is the wrong move from the dead end.</p>

<h2>A few ants that roll dice</h2>
<figure><div class="frame"><iframe src="replay/dice-load.html" title="Replay: AI ants with three dice-rolling ants" loading="lazy" scrolling="no"></iframe></div>
<figcaption>__CAP_dice-load__</figcaption></figure>
<p class="pending">Waiting: seeds 2 and 3 of the dice arms and all three hold-only check runs. The dice ants were rarely on the load when it left the dead end (M-0082), so this section may change entirely.</p>

<h2>The limits, plainly</h2>
<p class="pending">To write.</p>
</main>
</body>
</html>
"""

KEY = ('<div class="key"><span><i style="background:#c27c1a"></i>just arrived, knows the way</span>'
       '<span><i style="background:#9c2b25"></i>pulling</span><span><i style="background:#8f887a"></i>holding on</span>'
       '<span><i style="background:#3f5225"></i>ant that is not AI</span>'
       '<span><i style="background:rgba(138,90,22,.5)"></i>path of the load</span></div>')


def ending(result: dict[str, Any]) -> str:
    """Say how a run ended, in a few words for the replay's strip."""
    why = str(result.get("stopped_by", ""))
    if why == "solved":
        return f"out, after {result['turns']} turns"
    if why.startswith("spending cap"):
        return f"stopped by its spending limit after {result['turns']} turns"
    return f"stopped: {why}"


def caption(config: dict[str, Any], result: dict[str, Any]) -> str:
    """Write a figure caption from a run's settings and result."""
    if config.get("brain") == "rule":
        who = f"{config['agents']} ants following the ants' own rule (no AI)"
    else:
        model = str(config["model"]).removeprefix("claude-").replace("-", " ", 1).replace("-", ".").title()
        sees = {"grip": "each feeling only its own grip", "load": "each seeing the whole load",
                "board": "each seeing the whole maze"}[str(config.get("vision", "grip"))]
        extra = int(config.get("rule_ants") or 0)
        who = f"{config['agents'] - extra} AI ants asking Claude {model}, {sees}"
        if extra:
            who += f", and {extra} ants that roll dice"
    spent = f", ${result['spent_usd']:.2f} of model calls" if result.get("spent_usd") else ""
    return f"A real run: {who}. Seed {config['seed']}. It ended {ending(result).replace('out,', 'out of the maze,')}{spent}."


def check_nothing_local(folder: Path) -> None:
    """Stop the build if a written page names a folder on this machine."""
    marks = (str(Path.home()), "/Users/", "/home/")
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in (".html", ".css", ".js", ".json"):
            text = path.read_text(errors="replace")
            for mark in marks:
                if mark in text:
                    raise SystemExit(f"{path} names a local folder ({mark})")


def main() -> int:
    """Write the draft pages."""
    import datetime
    import subprocess

    board, load, _, _ = CONDITIONS["small, with skirt"]
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "replay").mkdir(parents=True)
    shutil.copy(HERE / "otr.css", OUT / "otr.css")
    story = STORY.replace("__FONTS__", FONTS).replace("__KEY__", KEY)
    for stem, shown in REPLAYS.items():
        run = RUNS / shown["record"]
        config = json.loads((run / "config.json").read_text())
        result = json.loads((run / "results.json").read_text())
        data = replay_data(board, load, run)
        page = (REPLAY_PAGE.replace("__TITLE__", f"Replay: {stem}").replace("__FONTS__", FONTS)
                .replace("__ARIA__", shown["aria"]).replace("__META__", json.dumps({"ending": ending(result)}))
                .replace("__DATA__", json.dumps(data, separators=(",", ":"))))
        (OUT / "replay" / f"{stem}.html").write_text(page)
        story = story.replace(f"__CAP_{stem}__", caption(config, result))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    built = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    (OUT / "index.html").write_text(story.replace("__COMMIT__", commit).replace("__BUILT__", built))
    check_nothing_local(OUT)
    for path in sorted(OUT.rglob("*.html")):
        print(f"{path.relative_to(HERE)}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
