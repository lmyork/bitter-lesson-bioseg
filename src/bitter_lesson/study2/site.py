"""Benchmark website (design §7.4, §16): a static site in site/ built from the analysis outputs, with no server
and no external scripts, so it can be hosted anywhere (GitHub Pages, Zenodo, a lab page).

  index.html   leaderboard by tier (overall skill and the six other headline scores with 95 % intervals, cost
               per image, skill per dollar), score definitions (what 0 and 1 mean), figures, studies, methods,
               downloads, how to score a new model
  data/        scorecard.csv, ranks.csv, pairwise.csv, generations.csv, model_by_study.csv
  figures/     the benchmark and paper figures

With simulated=True the site is built from the simulated outputs and every page carries a SIMULATED banner."""

from __future__ import annotations

import html
import json
import shutil

import pandas as pd

from . import config as C

SCORE_DEFS = [
    ("overall", "Overall skill", "Primary score per image, rescaled so 0 = the best constant answer and 1 = a "
     "perfect answer on the standard 1024 grid; mean over the 10 studies."),
    ("format", "Follows the format", "Share of outputs fully compliant: an image came back, it is a label map, "
     "the requested aspect ratio, the grey padding painted black. 1 = every output compliant."),
    ("coded", "Codes every pixel", "Share of content pixels within RGB 60 of an allowed colour, relative to the "
     "perfect answer. 1 = as fully coded as a perfect answer."),
    ("pure", "Pure colours", "Share of content pixels within RGB 16 of an allowed colour (instance studies: "
     "black, or a flat vivid colour), relative to the perfect answer."),
    ("foreground", "Finds the foreground", "Skill on the mean of foreground and background IoU. 0 = no better "
     "than a constant answer; 1 = as good as a perfect answer."),
    ("alignment", "Stays aligned", "Among valid outputs only (n shown): share not shifted by more than 3 px of the "
     "1024 grid in a way that costs at least 0.05 skill. 1 = never misaligned. A model with few valid outputs "
     "is judged on few images."),
    ("counting", "Counts objects", "Aggregate count accuracy (rosette leaves, cells, colonies), on the skill "
     "scale; it does not check that each object is in the right place."),
]

CSS = """
:root{--ink:#1f2328;--ink2:#57606a;--line:#d0d7de;--bg:#ffffff;--soft:#f6f8fa;--acc:#2f6fdd}
@media (prefers-color-scheme:dark){:root{--ink:#e6edf3;--ink2:#9da7b3;--line:#30363d;--bg:#0d1117;--soft:#161b22;--acc:#6ea8fe}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1180px;margin:auto;padding:24px}h1{font-size:28px;margin:8px 0}h2{margin-top:40px;border-bottom:1px solid var(--line);padding-bottom:6px}
.sub{color:var(--ink2)}.banner{background:#b42318;color:#fff;padding:10px 24px;font-weight:600;text-align:center}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{cursor:pointer;background:var(--soft);position:sticky;top:0}td:nth-child(3),th:nth-child(3),td:nth-child(4),th:nth-child(4),td:nth-child(5),th:nth-child(5){text-align:left}
.ci{color:var(--ink2);font-size:12px}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}.figs figure{margin:0}.figs img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{color:var(--ink2);font-size:13px}dl{display:grid;grid-template-columns:200px 1fr;gap:6px 16px}dt{font-weight:600}
code,pre{background:var(--soft);border-radius:4px;padding:1px 4px}pre{padding:12px;overflow:auto}
.wrap{overflow-x:auto}table.plain td,table.plain th{text-align:left}
"""

JS = """
document.querySelectorAll('table.sortable th').forEach((th,i)=>th.addEventListener('click',()=>{
 const t=th.closest('table'),b=t.tBodies[0],rows=[...b.rows];
 const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
 rows.sort((a,c)=>{const x=a.cells[i].dataset.v??a.cells[i].textContent,y=c.cells[i].dataset.v??c.cells[i].textContent;
  const nx=parseFloat(x),ny=parseFloat(y);return (isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny)*(asc?1:-1)});
 rows.forEach(r=>b.appendChild(r));}));
"""

FIGS = [
    ("bench_scorecard.png", "The seven headline scores per model, ordered by rank, with 95 % intervals; dashed lines "
     "separate tiers."),
    ("bench_value.png", "Overall skill against cost per image (log scale); the line is the cost-skill frontier."),
    ("fig2_heatmap.png", "Primary score per model and study (current generation)."),
    ("bench_generations.png", "Earliest against current model per lab, overall skill on the same images."),
    ("fig3_emergence.png", "Emergence (H2): earliest and current model per lab, primary score."),
    ("fig5a_forest_thick.png", "Meta-analysis (H3a): within-study correlation of score with target fineness."),
    ("fig5b_forest_bhatt.png", "Meta-analysis (H3b): within-study correlation of score with colour separation."),
    ("fig6_zoom_separation.png", "Zoom (H4) and separation challenge (H5′): paired differences."),
    ("fig1_overview.png", "One input and its reference per study."),
    ("fig4_what_changed.png", "Earliest and current model per lab on the median image of each study."),
    ("fig7_failures.png", "Failure modes."),
]


def _f(x, d=2):
    try:
        return "" if pd.isna(x) else f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return html.escape(str(x))


def leaderboard(card: pd.DataFrame) -> str:
    """One row per model; the tier is a column, so sorting by any column keeps it. Cost is shown as $ / image;
    skill per dollar is in the downloads and the value figure, not a ranking column."""
    from .models import BY_TAG
    c = card.sort_values(["tier", "rank"]) if "tier" in card else card.sort_values("overall", ascending=False)
    head = ["Tier", "Rank", "Model", "Lab", "Gen."] + [lab for _, lab, _ in SCORE_DEFS] + ["$ / image"]
    gen_name = {"T1": "current", "T0": "earliest", "R": "open ref."}
    rows = []
    for r in c.itertuples():
        m = BY_TAG.get(r.model)
        tier = getattr(r, "tier", "")
        cells = [f'<td data-v="{_f(tier, 0)}">{_f(tier, 0)}</td>',
                 f'<td data-v="{_f(getattr(r, "rank", ""), 0)}">{_f(getattr(r, "rank", ""), 0)}'
                 f'<span class="ci"> ({_f(getattr(r, "rank_lo", ""), 0)}–{_f(getattr(r, "rank_hi", ""), 0)})</span></td>',
                 f"<td>{html.escape(m.name if m else str(r.model))}</td>", f"<td>{html.escape(m.lab if m else '')}</td>",
                 f"<td>{gen_name.get(getattr(r, 'gen', ''), getattr(r, 'gen', ''))}</td>"]
        for k, _, _ in SCORE_DEFS:
            v, lo, hi = getattr(r, k, None), getattr(r, f"{k}_lo", None), getattr(r, f"{k}_hi", None)
            note = f" n={_f(getattr(r, 'alignment_n', ''), 0)}" if k == "alignment" else ""
            cells.append(f'<td data-v="{_f(v, 4)}">{_f(v)}<br><span class="ci">{_f(lo)}–{_f(hi)}{note}</span></td>')
        cells.append(f'<td data-v="{_f(getattr(r, "cost_per_image", ""), 4)}">{_f(getattr(r, "cost_per_image", ""), 3)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    th = "".join(f"<th>{h}</th>" for h in head)
    return (f'<div class="wrap"><table class="sortable"><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}'
            f"</tbody></table></div>")


def studies_table() -> str:
    rows = "".join(f"<tr><td>{s.number}</td><td>{html.escape(s.title)}</td><td>{s.task}</td><td>{s.primary}</td>"
                   f"<td>{s.trait}</td></tr>" for s in C.STUDIES)
    return ("<table class=\"plain\"><thead><tr><th>#</th><th>Study</th><th>Task</th><th>Primary score</th><th>Trait</th></tr>"
            f"</thead><tbody>{rows}</tbody></table>")


def build(simulated: bool = False, out_dir=None) -> str:
    base = C.OUT / "simulated" if simulated else C.OUT
    ana, figs = base / "analysis", base / "figures"
    out = out_dir or (C.ROOT / ("site-preview" if simulated else "site"))
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "figures").mkdir()
    card = pd.read_csv(ana / "scorecard.csv") if (ana / "scorecard.csv").is_file() else pd.DataFrame()
    for f in ("scorecard.csv", "ranks.csv", "pairwise.csv", "generations.csv", "model_by_study.csv"):
        if (ana / f).is_file():
            shutil.copy(ana / f, out / "data" / f)
    shown = []
    for f, cap in FIGS:
        if (figs / f).is_file():
            shutil.copy(figs / f, out / "figures" / f)
            shown.append(f'<figure><img src="figures/{f}" alt="{html.escape(cap)}" loading="lazy">'
                         f"<figcaption>{html.escape(cap)}</figcaption></figure>")
    from .models import BY_TAG, REFS, T0, T1
    res = json.loads((ana / "results.json").read_text()) if (ana / "results.json").is_file() else {}
    h1 = (res.get("family_A") or {}).get("H1") or {}
    h2 = (res.get("family_A") or {}).get("H2") or {}
    osf = (C.ROOT / "prereg" / "OSF.txt")
    osf_url = osf.read_text().strip() if osf.is_file() else ""
    banner = ('<div class="banner">SIMULATED OUTPUTS: these numbers test the pipeline and are not results</div>'
              if simulated else "")
    key = []
    if h1:
        key.append(f"<li>Breadth (H1): {'holds' if h1.get('holds') else 'does not hold'}; models meeting it: "
                   f"{html.escape(', '.join(BY_TAG[t].name if t in BY_TAG else t for t in h1.get('models_meeting', [])))}.</li>")
    if h2:
        ci = h2.get("ci95") or [None, None]
        key.append(f"<li>Emergence (H2): current minus earliest model, {_f(h2.get('estimate'))} "
                   f"(95 % CI {_f(ci[0])} to {_f(ci[1])}).</li>")
    defs = "".join(f"<dt>{lab}</dt><dd>{html.escape(d)}</dd>" for _, lab, d in SCORE_DEFS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plant and microbe segmentation by image generators: benchmark v1</title><style>{CSS}</style></head><body>
{banner}<main>
<h1>Can general image generators segment plants and microbes?</h1>
<p class="sub">Benchmark v1 (round 1): {len(C.STUDIES)} studies; {len(T1)} current models and {len(REFS)}
open-weight references on every benchmark image, and the {len(T0)} earliest models on a subset; one frozen prompt
protocol, scored on a common skill scale. Pre-registered{f' (<a href="{html.escape(osf_url)}">OSF</a>)' if osf_url else ''}; every input,
output, score and line of code is released.</p>
<ul>{''.join(key)}</ul>
<h2>Leaderboard</h2>
<p class="sub">Models in one tier are not separated by the benchmark (overlapping 95 % rank intervals). Click a
column to sort. Grey numbers are 95 % intervals.</p>
{leaderboard(card) if len(card) else '<p>No scorecard yet.</p>'}
<h2>What the scores mean</h2><dl>{defs}</dl>
<p class="sub">The checks (format, coded, pure, aligned, counting) separate models that fail from models that follow
the instructions; the room left between the best models is in overall skill and foreground.</p>
<h2>Figures</h2><div class="figs">{''.join(shown)}</div>
<h2>Studies</h2>{studies_table()}
<h2>Downloads</h2><ul>
<li><a href="data/scorecard.csv">scorecard.csv</a> · <a href="data/ranks.csv">ranks.csv</a> ·
<a href="data/pairwise.csv">pairwise.csv</a> · <a href="data/generations.csv">generations.csv</a> ·
<a href="data/model_by_study.csv">model_by_study.csv</a></li>
<li>Data release (inputs, references, every raw model output, scores, call records): see the release DOI.</li>
<li>Code, design document and change log: the repository.</li></ul>
<h2>Score a new model</h2>
<p>Add the model to <code>models.py</code> (generation <code>R</code> keeps it off the confirmatory
tests), then run it on the frozen images only; scores land on the same scale and anchors:</p>
<pre>.venv/bin/python -I scripts/28_study2.py run refs --models NEWTAG            # dry run: calls and cost
.venv/bin/python -I scripts/28_study2.py run refs --models NEWTAG --yes      # cached calls are free
make rescore</pre>
<p class="sub">Every image comes from a public dataset, so later models may have seen them; later versions add a
hidden set (design §7.5).</p>
</main><script>{JS}</script></body></html>"""
    (out / "index.html").write_text(page)
    return str(out / "index.html")
