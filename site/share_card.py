"""
The share card of "Piano Movers": the picture a link to the page unfurls into.

``render`` returns a 1600 by 900 page in the site's masthead style, with its
numbers taken from the run records. ``write`` saves it beside the build and,
when Chrome is on the machine, photographs it into ``share-card.png``.
"""

from __future__ import annotations

import subprocess  # nosec B404 - one fixed command, to photograph the card
from pathlib import Path
from typing import Any

from page_story import HEADLINE

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

STYLE = """
  html,body{margin:0;width:1600px;height:900px;overflow:hidden;background:var(--bg);}
  .frame{position:absolute;inset:28px;border:2px solid rgba(32,28,22,.34);}
  .in{position:absolute;left:88px;right:88px;top:66px;bottom:58px;display:flex;flex-direction:column;}
  .mh{display:flex;justify-content:space-between;align-items:flex-end;}
  .brand{font-family:var(--sans);font-weight:600;font-size:33px;letter-spacing:.34em;text-transform:uppercase;color:var(--ink);}
  .tag{font-family:var(--mono);font-size:19px;letter-spacing:.2em;text-transform:uppercase;color:var(--mute);}
  .rule-strong{height:4px;background:var(--ink);margin-top:20px;flex:none;} .rule-hair{height:1.5px;background:var(--ink);margin-top:5px;flex:none;}
  h1{margin:38px 0 0;font-family:var(--sans);font-weight:600;font-size:58px;line-height:1.1;letter-spacing:-.012em;color:var(--ink);}
  h1 i{font-weight:600;}
  p.lede{margin:24px 0 24px;font-family:var(--sans);font-size:29px;line-height:1.36;color:var(--body);max-width:1340px;}
  .ledger{margin-top:auto;display:grid;grid-template-columns:1fr 2px 1fr;border-top:2px solid var(--ink);border-bottom:2px solid var(--ink);}
  .ledger .div{background:var(--ink);}
  .col{padding:20px 0 22px;} .col + .div + .col{padding-left:18px;}
  .k{font-family:var(--mono);font-size:18px;letter-spacing:.22em;text-transform:uppercase;color:var(--mute);}
  .n{font-family:var(--sans);font-weight:600;font-size:98px;line-height:1;font-variant-numeric:tabular-nums;margin-top:8px;}
  .n.red{color:var(--red);} .n.green{color:var(--green);}
  .cap{font-family:var(--sans);font-size:27px;line-height:1.25;color:var(--ink);margin-top:10px;max-width:600px;}
  .foot{display:flex;justify-content:space-between;margin-top:22px;font-family:var(--mono);font-size:18px;letter-spacing:.2em;text-transform:uppercase;color:var(--mute);}
"""


def render(f: dict[str, Any], fonts: str, css_href: str = "otr.css") -> str:
    """
    Return the share card as an HTML page of 1600 by 900 pixels.

    Parameters
    ----------
    f : dict[str, Any]
        ``facts.gather()``.
    fonts : str
        The address of the web fonts' stylesheet.
    css_href : str
        Where the site's stylesheet is, as the page will load it.

    Returns
    -------
    str
        One HTML document.
    """
    grip, rule, chance = f["grip"], f["rule"], f["chance"]
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Piano Movers: share card</title>
<link rel="stylesheet" href="{fonts}">
<link rel="stylesheet" href="{css_href}">
<style>{STYLE}</style>
<div class="frame"></div>
<div class="in">
  <div class="mh"><span class="brand">Piano Movers</span><span class="tag">A Marcus experiment</span></div>
  <div class="rule-strong"></div><div class="rule-hair"></div>
  <h1>{HEADLINE[0]}<br><i>{HEADLINE[1]}</i></h1>
  <p class="lede">Thirty copies of an AI model, one T-shaped load, two narrow openings, no leader and no way to talk.</p>
  <div class="ledger">
    <div class="col"><div class="k">AI agents</div><div class="n green">{grip['solved']} of {grip['n']}</div>
      <div class="cap">runs got the load out, feeling only their grip</div></div>
    <div class="div"></div>
    <div class="col"><div class="k">The real ants' habits</div><div class="n">{rule['solved']} of {rule['n']}</div>
      <div class="cap">runs got it out. Agents pulling at random: {chance['solved']} of {chance['n']}.</div></div>
  </div>
  <div class="foot"><span>marcus-ai.dev/piano-movers</span><span>Open source · MIT</span></div>
</div>
</html>
"""


def write(f: dict[str, Any], fonts: str, here: Path, out: Path) -> bool:
    """
    Write the share card's page beside the build, and photograph it into ``out/share-card.png``.

    Parameters
    ----------
    f : dict[str, Any]
        ``facts.gather()``.
    fonts : str
        The address of the web fonts' stylesheet.
    here : Path
        The site folder, which holds ``otr.css``; the card's page is written there.
    out : Path
        The built pages' folder.

    Returns
    -------
    bool
        Whether the picture was made; it needs Chrome and, for the web fonts, a connection.
    """
    page = here / "share-card.html"
    page.write_text(render(f, fonts, (here / "otr.css").as_uri()))
    if not CHROME.exists():
        return False
    picture = out / "share-card.png"
    subprocess.run(  # nosec B603
        [str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars",
         f"--user-data-dir={here / '.chrome-profile'}", "--window-size=1600,900",
         "--force-device-scale-factor=1", "--virtual-time-budget=4000",
         f"--screenshot={picture}", page.as_uri()],
        capture_output=True, timeout=120, check=False)
    return picture.is_file()
