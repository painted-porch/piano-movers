"""
Build the draft pages of the piano-movers story from the run records.

Usage, from the repository root::

    .venv/bin/python site/build.py

It writes ``site/piano-movers/``: a draft story (``index.html``), laid out
like the site's other experiment pages (``page.css`` is the layout of "The
First Pellet", copied from marcus-ai.dev on 2026-12-09), whose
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
<title>Piano Movers</title>
<meta name="description" content="DRAFT, not for publication. AI ants carry a T-shaped load through a maze, coordinating only through a shared board.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="__FONTS__">
<link rel="stylesheet" href="otr.css">
<style>
__PAGE_CSS__
  .draft{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--red);border:1.5px dashed var(--red);padding:10px 12px;margin:0 0 18px;background:var(--panel);}
  .pending{font-family:var(--mono);font-size:14px;line-height:1.45;color:var(--amber);border:1px dashed var(--amber);padding:9px 12px;margin:12px 0 16px;background:var(--panel);}
  .reals{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0 6px;align-items:start;}
  .reals .col{display:flex;flex-direction:column;gap:14px;}
  .reals h3{font-family:var(--mono);font-size:13px;font-weight:400;letter-spacing:.18em;text-transform:uppercase;color:var(--red);margin:0;}
  .reals figure{margin:0;}
  @media (max-width:560px){ .reals{grid-template-columns:1fr;} }
  .reals .yt{position:relative;aspect-ratio:16/9;background:var(--inner);border:1px solid var(--line);}
  .reals .yt iframe{position:absolute;inset:0;width:100%;height:100%;border:0;}
  .reals figcaption{margin-top:6px;}
  .credit{font-family:var(--mono);font-size:12.5px;color:var(--mute);line-height:1.45;margin-top:10px;}
  .key{display:flex;flex-wrap:wrap;gap:6px 16px;font-family:var(--mono);font-size:13px;color:var(--mute);margin-top:6px;}
  .key i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:5px;vertical-align:-1px;}
</style>
</head>
<body>
<div id="otr-bar">
  <span class="brand">PIANO MOVERS</span>
  <span style="display:flex;gap:8px;align-items:center;">
    <span class="otr-label">Put it on the record →</span>
    <a class="github-button" href="https://github.com/painted-porch/marcus" data-icon="octicon-star" data-show-count="true" data-size="large" data-color-scheme="no-preference: light; light: light; dark: light;" target="_blank" rel="noopener" aria-label="Star painted-porch/marcus on GitHub">Star</a>
  </span>
</div>
<div class="otr-frame" aria-hidden="true"></div>
<nav class="dots" id="dots" aria-label="Sections"></nav>
<div id="scroller">

<section class="panel" id="p0"><div class="inner">
  <div class="mh-block">
    <div class="mh"><span class="mh-brand">Piano Movers</span><span class="mh-file">File № 6 · Dec 2026</span></div>
    <div class="rule-strong" style="margin-top:9px"></div><div class="rule-hair"></div>
  </div>
  <p class="draft">DRAFT. Not for publication. Boxes marked "to write" or "waiting" are not finished; "waiting" depends on runs still going. Built __BUILT__ from piano-movers __COMMIT__.</p>
  <span class="eyebrow">An experiment, with every run on the record</span>
  <h1>Ants carry furniture through a maze without a word. <span class="grad">Can AI agents?</span></h1>
  <p class="standfirst">Marcus is open-source software for running AI agents as a team. The agents never message each other. They share one board, take their work from it, and write down what they did. <span class="pending" style="display:inline;padding:1px 4px;">To write: what this page tests, in one or two sentences.</span></p>
  <p class="byline">By Lawrence Gray, PhD, Gray Labs, who built Marcus. The puzzle, and the films of real ants and people on this page, come from Dreyer and colleagues' 2025 study in <i>PNAS</i>. Its authors took no part in this work, and nothing here implies their endorsement. Every run on this page left a record, and <a href="record.html">the record page</a> lists each one with what it cost.</p>
  <div class="problem">
    <span class="ledg-tag">Thirty AI agents · one T-shaped load · a maze with two narrow openings</span>
    <div class="ledg-sub pending">To write: the picture a stranger can follow (the load, the two openings, the dead end, an agent that can only feel its own grip).</div>
    <div class="ledg-stat"><span class="ledg-num green">?</span><span class="ledg-cap">Waiting: the headline number, once the dice-ant and hold-only runs are in.</span></div>
  </div>
</div></section>

<section class="panel" id="p1"><div class="inner">
  <span class="eyebrow">The real experiment</span>
  <h2>Ants and people, carrying the same T through the same slits</h2>
  <p class="pending">To write: what Dreyer and colleagues built, and what they found. Ant groups did better the larger they were; people did worse in groups when they could not talk, falling back on the most obvious moves.</p>
  <div class="reals">
__REALS__
  </div>
  <p class="credit">Videos: Ofer Feinerman's lab, Weizmann Institute of Science, shown from the lab's own YouTube channel. From T. Dreyer, A. Haluts, A. Korman, N. Gov, E. Fonio and O. Feinerman, "Comparing cooperative geometric puzzle solving in ants versus humans", <i>PNAS</i> 122(1), e2414274121 (2025), <a href="https://doi.org/10.1073/pnas.2414274121" target="_blank" rel="noopener">doi.org/10.1073/pnas.2414274121 ↗</a>. They are the authors' work, not ours.</p>
</div></section>

<section class="panel" id="p2"><div class="inner">
  <span class="eyebrow">The setup</span>
  <h2>The same puzzle, on a Marcus board</h2>
  <p class="pending">To write: the simulation rebuilt from the paper's own model of the ants; the board as the only channel (each place on the load is a card an agent takes; each second the agent reads what its grip feels off the board and posts what it does); one turn a second.</p>
</div></section>

<section class="panel" id="p3"><div class="inner">
  <div>
    <div class="record-cap"><div class="rc-title">Exhibit A:<span class="rc-sub"> the ants' own rule</span></div>
      <div class="rc-meta">30 agents · no model, no cost · single run</div></div>
    <div class="record-rule" style="margin-top:9px"></div><div class="record-rule d"></div>
  </div>
  <p class="pending">To write: the first thirty agents are not AI. Each plays the paper's rule for one ant: a newcomer pulls toward the next opening for about eleven seconds, then rolls dice to pull, hold or let go.</p>
  <figure>
    <div class="anim" data-anim style="aspect-ratio:__ASPECT__"><iframe src="replay/rule.html" title="Replay: thirty agents following the ants' own rule" loading="lazy" scrolling="no"></iframe><div class="fallback">Thirty agents following the ants' own rule carry the load out of the maze.</div></div>
    <figcaption>__CAP_rule__</figcaption>
    __KEY__
  </figure>
</div></section>

<section class="panel" id="p4"><div class="inner">
  <div>
    <div class="record-cap"><div class="rc-title">Exhibit B:<span class="rc-sub"> AI ants that feel only their own grip</span></div>
      <div class="rc-meta">Claude Haiku 5.5 · 5 runs · $1.59</div></div>
    <div class="record-rule" style="margin-top:9px"></div><div class="record-rule d"></div>
  </div>
  <p class="pending">To write: 5 of 5 runs got the load out, in 250 to 614 turns.</p>
  <figure>
    <div class="anim" data-anim style="aspect-ratio:__ASPECT__"><iframe src="replay/grip.html" title="Replay: AI ants that feel only their grip" loading="lazy" scrolling="no"></iframe><div class="fallback">AI ants that feel only their grip carry the load out.</div></div>
    <figcaption>__CAP_grip__</figcaption>
  </figure>
</div></section>

<section class="panel" id="p5"><div class="inner">
  <div>
    <div class="record-cap"><div class="rc-title">Exhibit C:<span class="rc-sub"> let them see the whole load</span></div>
      <div class="rc-meta">Claude Haiku 5.5 · waiting on the last runs</div></div>
    <div class="record-rule" style="margin-top:9px"></div><div class="record-rule d"></div>
  </div>
  <figure>
    <div class="anim" data-anim style="aspect-ratio:__ASPECT__"><iframe src="replay/load-stuck.html" title="Replay: AI ants that see the whole load" loading="lazy" scrolling="no"></iframe><div class="fallback">AI ants that see the whole load jam it in the dead end.</div></div>
    <figcaption>__CAP_load-stuck__</figcaption>
  </figure>
  <p class="pending">To write: once jammed, about four in five of their choices are "hold, don't pull", and their reasons say they are waiting for someone else to move it ("I'll hold for now and watch for any movement or tug").</p>
</div></section>

<section class="panel" id="p6"><div class="inner">
  <div>
    <div class="record-cap"><div class="rc-title">Exhibit D:<span class="rc-sub"> the dead end, asked again</span></div>
      <div class="rc-meta">Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2 · 60 moments · $14.85</div></div>
    <div class="record-rule" style="margin-top:9px"></div><div class="record-rule d"></div>
  </div>
  <p class="pending">To write, with a chart: the same jammed moments sent to stronger models, and each answer tested in the simulator. Opus 5.5 and Fable 5.2 push the load deeper; "pull toward the nest" is the wrong move from the dead end. The people in the real experiment did something similar when they could not talk.</p>
</div></section>

<section class="panel" id="p7"><div class="inner">
  <div>
    <div class="record-cap"><div class="rc-title">Exhibit E:<span class="rc-sub"> three ants that roll dice</span></div>
      <div class="rc-meta">Claude Haiku 5.5 and three rule agents · waiting on the runs</div></div>
    <div class="record-rule" style="margin-top:9px"></div><div class="record-rule d"></div>
  </div>
  <figure>
    <div class="anim" data-anim style="aspect-ratio:__ASPECT__"><iframe src="replay/dice-load.html" title="Replay: AI ants with three dice-rolling ants" loading="lazy" scrolling="no"></iframe><div class="fallback">AI ants with three dice-rolling ants carry the load out.</div></div>
    <figcaption>__CAP_dice-load__</figcaption>
  </figure>
  <p class="pending">Waiting: two more runs of each kind, and the check runs where the three extra ants only hold on. The dice-rolling ants were rarely on the load when it left the dead end, so this section may change entirely.</p>
</div></section>

<section class="panel" id="p8"><div class="inner">
  <span class="eyebrow">What this says about Marcus</span>
  <h2>To write</h2>
  <p class="pending">To write once the results are in.</p>
</div></section>

<section class="panel" id="p9"><div class="inner">
  <span class="eyebrow">What this does not show</span>
  <h2>The limits, plainly</h2>
  <p class="pending">To write.</p>
  <div class="cta">
    <div class="links">
      <a class="plink go" href="record.html">The record: every run and its cost →</a>
      <a class="plink" href="../the-first-pellet/">The First Pellet →</a>
      <a class="plink" href="../termites-dont-hold-meetings/">Termites Don't Hold Meetings →</a>
      <a class="plink" href="https://github.com/painted-porch/marcus" target="_blank" rel="noopener">Marcus on GitHub ↗</a>
    </div>
    <p class="foot" style="margin-top:14px">The replays are drawn from each run's own record of every turn and are not animations of a rule. The models are Anthropic's Claude Haiku 5.5, Claude Sonnet 5.5, Claude Opus 5.5 and Claude Fable 5.2, called through the public API as shipped. Anthropic took no part in this work, and nothing here implies its endorsement. <span class="pending" style="display:inline;padding:1px 4px;">Waiting: the page's total model cost.</span> Contact: <a href="mailto:info@graylabs.ai">info@graylabs.ai</a>.</p>
  </div>
</div></section>

</div>
<script>
__DOTS_JS__
</script>
</body>
</html>
"""

DOTS_JS = r"""(function(){
  "use strict";
  var panels = Array.prototype.slice.call(document.querySelectorAll(".panel"));
  var dots = document.getElementById("dots");
  panels.forEach(function(p, i){
    var a = document.createElement("a");
    a.href = "#" + p.id;
    a.setAttribute("aria-label", "Section " + (i + 1));
    dots.appendChild(a);
  });
  var links = Array.prototype.slice.call(dots.children);
  var io = new IntersectionObserver(function(entries){
    entries.forEach(function(entry){
      if (!entry.isIntersecting) { return; }
      var i = panels.indexOf(entry.target);
      links.forEach(function(l, k){ l.classList.toggle("on", k === i); });
    });
  }, {threshold: 0.3});
  panels.forEach(function(p){ io.observe(p); });
  Array.prototype.forEach.call(document.querySelectorAll("[data-anim]"), function(box){
    var frame = box.querySelector("iframe");
    if (!frame || !window.fetch) { return; }
    fetch(frame.getAttribute("src"), {method: "HEAD"}).then(function(r){
      if (!r.ok) { box.classList.add("missing"); }
    }).catch(function(){ box.classList.add("missing"); });
  });
})();"""

#: The lab's raw experiment videos (Ofer Feinerman's YouTube channel), in the paper's order.
REALS = {
    "Ants": [
        ("wUw_NWk4rOA", "One ant", "A single ant tries the puzzle alone."),
        ("ZNLtl6KdC34", "A small group of ants", "A few ants carry the T together."),
        ("x85O9tRgyeQ", "A large group of ants", "Many ants carry it. Ant groups did better the larger they were."),
    ],
    "People": [
        ("s7W-r8LNqfI", "One person", "One person, using memory and a plan, did better than one ant."),
        ("LZNdl6jOm0k", "A large group of people", "Twenty-six people carry a larger copy together."),
    ],
}


def reals() -> str:
    """Return the embedded real-experiment videos, ants in one column and people in the other."""
    columns = []
    for heading, videos in REALS.items():
        figures = "\n".join(
            f'      <figure><div class="yt"><iframe src="https://www.youtube-nocookie.com/embed/{vid}" title="{title}:'
            f' from the real experiment (Feinerman lab)" loading="lazy"'
            f' allow="encrypted-media; picture-in-picture; fullscreen"'
            f' referrerpolicy="strict-origin-when-cross-origin"></iframe></div>'
            f'<figcaption><b>{title}.</b> {what}</figcaption></figure>'
            for vid, title, what in videos)
        columns.append(f'    <div class="col"><h3>{heading}</h3>\n{figures}\n    </div>')
    return "\n".join(columns)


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
    return (f"A replay of a real run, not an animation of a rule: {who}. Seed {config['seed']}. It ended "
            f"{ending(result).replace('out,', 'out of the maze,')}{spent}.")


def kernel(config: dict[str, Any]) -> str:
    """
    Name the kernel a run used by its public repository and commit, as the site's other replays do.

    Parameters
    ----------
    config : dict[str, Any]
        The run's settings; ``checkout`` is the local kernel copy it ran on.

    Returns
    -------
    str
        ``painted-porch/marcus @ <full commit> (<n> dirty)``; the local folder is never named.
    """
    import subprocess

    checkout = str(config["checkout"])
    sha = subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], check=True, capture_output=True,
                         text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", checkout, "status", "--porcelain"], check=True, capture_output=True,
                           text=True).stdout.splitlines()
    return f"painted-porch/marcus @ {sha} ({len(dirty)} dirty)"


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
    end, breadth = board.slit2 + board.wall + 1.3 * load.length, board.breadth
    # The replay draws the maze with a 3% margin all round under a 30 px strip; at the column's 640 px
    # width that is this shape, so the maze fills the well's width with no bands at the sides.
    pad = 0.03 * end
    aspect = f"640/{round(640 * (breadth + 2 * pad) / (end + 2 * pad) + 30)}"
    story = (STORY.replace("__FONTS__", FONTS).replace("__KEY__", KEY).replace("__ASPECT__", aspect)
             .replace("__PAGE_CSS__", (HERE / "page.css").read_text()).replace("__DOTS_JS__", DOTS_JS).replace("__REALS__", reals()))
    for stem, shown in REPLAYS.items():
        run = RUNS / shown["record"]
        config = json.loads((run / "config.json").read_text())
        result = json.loads((run / "results.json").read_text())
        data = replay_data(board, load, run)
        page = (REPLAY_PAGE.replace("__TITLE__", f"Replay: {stem}").replace("__FONTS__", FONTS)
                .replace("__ARIA__", shown["aria"])
                .replace("__META__", json.dumps({"ending": ending(result), "kernel": kernel(config)}))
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
