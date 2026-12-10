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

import html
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
        "record": "step9/base-rule-seed3",
        "aria": "A replay of a real run. Thirty agents that follow the real ants' habits, a few lines of code and no AI,"
                " carry a T-shaped load out of the maze.",
    },
    "grip": {
        "record": "step7/haiku-grip-seed5",
        "aria": "A replay of a real run. Thirty AI agents asking Claude Haiku 5.5, each feeling only its own grip,"
                " carry the load into the dead end several times, back it out, and carry it through both openings.",
    },
    "load-stuck": {
        "record": "step7/haiku-load-seed1",
        "aria": "A replay of a real run. Thirty AI agents asking Claude Haiku 5.5, each able to see the whole load,"
                " push it into the dead end and mostly hold still there until the run's money runs out.",
    },
    "think-load": {
        "record": "step10/think-load-seed1",
        "aria": "A replay of a real run. Thirty AI agents asking Claude Haiku 5.5 with thinking at high effort, each"
                " able to see the whole load, get it stuck in the second room for a long time, then carry it out.",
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
<meta name="description" content="Thirty AI agents carry a T-shaped load through a maze the way ants do, coordinating only through a shared board, with no leader and no talking.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="__FONTS__">
<link rel="stylesheet" href="otr.css">
<style>
__PAGE_CSS__
__EXTRA_CSS__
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

__PANELS__

</div>
<script>
__DOTS_JS__
</script>
</body>
</html>
"""

#: Shown at the top of both pages until Larry says to publish.
DRAFT = ('<p class="draft">DRAFT. Not for publication. Built __BUILT__ from piano-movers __COMMIT__.__PENDING__</p>')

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
       ''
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
        who = f"{config['agents']} agents following the real ants' habits (no AI)"
    else:
        model = str(config["model"]).removeprefix("claude-").replace("-", " ", 1).replace("-", ".").title()
        sees = {"grip": "each feeling only its own grip", "load": "each seeing the whole load",
                "board": "each seeing the whole room"}[str(config.get("vision", "grip"))]
        thinking = "thinking at high effort" if config.get("thinking") == "high" else "thinking off"
        extra = int(config.get("rule_ants") or 0)
        who = f"{config['agents'] - extra} AI agents asking Claude {model} with {thinking}, {sees}"
        if extra:
            who += f", and {extra} rule agents"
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


def pending(f: dict[str, Any]) -> str:
    """Name the runs still going whose results the page shows as unfinished."""
    open_runs = [r["name"] for r in f["think"].values() if r["outcome"] == "running"]
    if f["large"] and f["large"]["run"]["outcome"] == "running":
        open_runs.append(f["large"]["run"]["name"])
    return f" Still running: {', '.join(open_runs)}." if open_runs else ""


#: The house head tags of the published pages, in place of the draft's ``noindex``.
HEAD_STORY = """<link rel="canonical" href="https://marcus-ai.dev/piano-movers/">
<meta property="og:type" content="article">
<meta property="og:site_name" content="On the Record">
<meta property="og:url" content="https://marcus-ai.dev/piano-movers/">
<meta property="og:title" content="Ants carry furniture through a maze without a word. So did thirty AI agents.">
<meta property="og:description" content="Thirty copies of an AI model carried a T-shaped load through two narrow openings, coordinating only through a shared board. They got it out in all five runs, and agents following the real ants' habits in four. Every run is on the record.">
<meta property="og:image" content="https://marcus-ai.dev/piano-movers/share-card.png">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1600">
<meta property="og:image:height" content="900">
<meta property="og:image:alt" content="Piano Movers. Ants carry furniture through a maze without a word. So did thirty AI agents. AI agents got the load out in 5 of 5 runs; agents following the real ants' habits in 4 of 5; agents pulling at random in 0 of 5.">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Piano Movers">
<meta name="twitter:description" content="Ants carry furniture through a maze without a word. So did thirty AI agents, coordinating only through a shared board.">
<meta name="twitter:image" content="https://marcus-ai.dev/piano-movers/share-card.png">"""
HEAD_RECORD = """<link rel="canonical" href="https://marcus-ai.dev/piano-movers/record.html">
<meta property="og:type" content="article">
<meta property="og:site_name" content="On the Record">
<meta property="og:url" content="https://marcus-ai.dev/piano-movers/record.html">
<meta property="og:title" content="The record: every run behind Piano Movers">
<meta property="og:description" content="Thirty copies of an AI model carried a T-shaped load through two narrow openings, coordinating only through a shared board. They got it out in all five runs, and agents following the real ants' habits in four. Every run is on the record.">
<meta property="og:image" content="https://marcus-ai.dev/piano-movers/share-card.png">
<meta property="og:image:type" content="image/png">
<meta property="og:image:width" content="1600">
<meta property="og:image:height" content="900">
<meta property="og:image:alt" content="Piano Movers. Ants carry furniture through a maze without a word. So did thirty AI agents. AI agents got the load out in 5 of 5 runs; agents following the real ants' habits in 4 of 5; agents pulling at random in 0 of 5.">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Piano Movers">
<meta name="twitter:description" content="Ants carry furniture through a maze without a word. So did thirty AI agents, coordinating only through a shared board.">
<meta name="twitter:image" content="https://marcus-ai.dev/piano-movers/share-card.png">"""
#: The scripts every published story and record page ends with: the site's page counter, and GitHub's star button on the story.
COUNTER = '<script data-goatcounter="https://graylabs.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>'
BUTTONS = '<script async defer src="https://buttons.github.io/buttons.js"></script>'


def published(page: str, head: str, scripts: str) -> str:
    """Turn a draft page into the published one: indexable, with the house head tags and closing scripts."""
    robots = '<meta name="robots" content="noindex">'
    if page.count(robots) != 1 or page.count("</body>") != 1:
        raise SystemExit("a page lacks the draft's noindex line or its closing body tag")
    page = "\n".join(line for line in page.split("\n") if not line.lstrip().startswith(".draft{"))
    return page.replace(robots, head).replace("</body>", scripts + "\n</body>")


def main() -> int:
    """Write the pages: the draft by default, the published pages with ``--publish``."""
    import argparse
    import datetime
    import subprocess

    import facts as facts_module
    import page_record
    import page_story
    import share_card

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true", help="write the pages as published: no draft notice, indexable")
    publish = parser.parse_args().publish
    f = facts_module.gather(publish=publish)
    replays: dict[str, dict[str, str]] = {}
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
        replays[stem] = {"caption": caption(config, result), "aspect": aspect}
    sys.path.insert(0, str(ROOT))
    from piano_movers.ant_brain import system_prompt

    prompt = "".join(f"<p>{html.escape(par).replace(chr(10), '<br>')}</p>" for par in system_prompt("grip").split("\n\n"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    built = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    draft = "" if publish else DRAFT.replace("__BUILT__", built).replace("__COMMIT__", commit).replace("__PENDING__", pending(f))
    panels = (page_story.panels(f, replays).replace("__KEY__", KEY).replace("__REALS__", reals())
              .replace("__PROMPT__", prompt).replace("__DRAFT__", draft))
    story = (STORY.replace("__FONTS__", FONTS).replace("__PAGE_CSS__", (HERE / "page.css").read_text())
             .replace("__EXTRA_CSS__", page_story.EXTRA_CSS).replace("__DOTS_JS__", DOTS_JS).replace("__PANELS__", panels))
    record = page_record.render(f, FONTS, draft)
    if publish:
        story = published(story, HEAD_STORY, COUNTER + "\n" + BUTTONS)
        record = published(record, HEAD_RECORD, COUNTER)
    (OUT / "index.html").write_text(story)
    (OUT / "record.html").write_text(record)
    share_card.write(f, FONTS, HERE, OUT)
    check_nothing_local(OUT)
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            print(f"{path.relative_to(HERE)}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
