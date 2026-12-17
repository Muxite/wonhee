"""The corpus page: scatter first (every post a dot), format table second, click a dot for its anatomy card, and
the counter (agent-hours, queue depth) on top. One self-contained HTML file, data inline, no CDN.

Colour: a scatter can carry three categorical hues before pairs stop being told apart (dataviz all-pairs cap), so
the three top-ranked formats get slots 1-3 and everything else is grey; the picker highlights any one format."""
from __future__ import annotations

import html
import json
from pathlib import Path

from wonhee.corpus import rank, store

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666;
--grid:#e6e6e6;--other:#b9b9b9;--s1:#257de0;--s2:#f47230;--s3:#00b894;font:14px/1.45 system-ui,sans-serif;
background:var(--surface-1);color:var(--text-primary);margin:0;padding:20px 24px;max-width:1280px}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--other:#5c5c5c;--s1:#338ced;--s2:#e76624;--s3:#00a888}}
body{margin:0;background:var(--surface-1)}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--text-secondary);margin:0 0 16px}
.counter{display:flex;gap:28px;flex-wrap:wrap;margin:8px 0 18px;font-variant-numeric:tabular-nums}
.counter div{display:flex;flex-direction:column}.counter b{font-size:22px;font-weight:600}
.counter span{color:var(--text-secondary);font-size:12px}
.row{display:flex;gap:16px;align-items:flex-start}#plot{flex:1 1 auto;min-width:0}
#card{flex:0 0 360px;background:var(--surface-2);border-radius:8px;padding:14px;font-size:13px;max-height:560px;
overflow:auto}#card h3{margin:0 0 6px;font-size:15px}#card table{border-collapse:collapse;width:100%}
#card td{padding:2px 4px;vertical-align:top;border-top:1px solid var(--grid)}
.ctl{margin:0 0 8px;color:var(--text-secondary)}select{font:inherit}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin:6px 0;color:var(--text-secondary);font-size:12px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
svg text{fill:var(--text-secondary);font-size:11px}.grid line{stroke:var(--grid)}
circle.dot{stroke:var(--surface-1);stroke-width:1.5;cursor:pointer}circle.dot.sel{stroke:var(--text-primary);stroke-width:2}
#tip{position:fixed;pointer-events:none;background:var(--surface-2);color:var(--text-primary);padding:6px 8px;
border-radius:6px;font-size:12px;box-shadow:0 2px 8px #0003;display:none;max-width:280px}
table.fmt{border-collapse:collapse;margin-top:18px;width:100%;font-variant-numeric:tabular-nums}
table.fmt th,table.fmt td{text-align:right;padding:4px 8px;border-bottom:1px solid var(--grid)}
table.fmt th:first-child,table.fmt td:first-child{text-align:left}.dim{color:var(--text-secondary)}
.note{color:var(--text-secondary);font-size:12px;margin-top:10px}
"""

JS = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const W = 860, H = 520, M = {l: 58, r: 12, t: 28, b: 36};
const svg = document.getElementById('svg'), tip = document.getElementById('tip');
const cutoff = Date.now() - D.window_days * 864e5;
const all = D.posts.filter(p => p.plays != null && p.posted_at);
const pts = all.filter(p => Date.parse(p.posted_at) >= cutoff);
document.getElementById('off').textContent = all.length - pts.length ? `${all.length - pts.length} posts older than ${D.window_days} days are off the chart (still in the table).` : '';
const ts = pts.map(p => Date.parse(p.posted_at)), ys = pts.map(p => Math.max(1, p.plays));
const x0 = Math.min(...ts), x1 = Math.max(...ts), ly0 = Math.floor(Math.log10(Math.min(...ys))),
      ly1 = Math.ceil(Math.log10(Math.max(...ys)));
const X = t => M.l + (t - x0) / Math.max(1, x1 - x0) * (W - M.l - M.r);
const Y = v => H - M.b - (Math.log10(Math.max(1, v)) - ly0) / Math.max(1, ly1 - ly0) * (H - M.t - M.b);
const NS = 'http://www.w3.org/2000/svg';
function el(n, a, p) { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]);
  (p || svg).appendChild(e); return e; }
const fmtN = v => v >= 1e6 ? (v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'K' : v;
let hi = null, sel = null;
function colour(f) {
  if (hi) return f === hi ? 'var(--s1)' : 'var(--other)';
  const i = D.top.indexOf(f); return i >= 0 ? `var(--s${i + 1})` : 'var(--other)';
}
function draw() {
  svg.innerHTML = '';
  const g = el('g', {class: 'grid'});
  for (let k = ly0; k <= ly1; k++) { const y = Y(10 ** k); el('line', {x1: M.l, x2: W - M.r, y1: y, y2: y}, g);
    el('text', {x: M.l - 6, y: y + 4, 'text-anchor': 'end'}).textContent = fmtN(10 ** k); }
  const span = x1 - x0, step = span > 120 * 864e5 ? 30 : span > 30 * 864e5 ? 7 : 1;
  for (let t = x0; t <= x1; t += step * 864e5) el('text', {x: X(t), y: H - 12, 'text-anchor': 'middle'})
      .textContent = new Date(t).toISOString().slice(5, 10);
  el('text', {x: 4, y: 12}).textContent = 'plays (log)';
  const order = pts.slice().sort((a, b) => (colour(a.format) === 'var(--other)') - (colour(b.format) === 'var(--other)')).reverse();
  for (const p of order) {
    const c = el('circle', {class: 'dot' + (p === sel ? ' sel' : ''), cx: X(Date.parse(p.posted_at)), cy: Y(p.plays),
      'data-code': p.code, r: p.mature ? 5 : 3.5, fill: colour(p.format), 'fill-opacity': p.mature ? 0.9 : 0.45});
    c.onmousemove = e => { tip.style.display = 'block'; tip.style.left = e.clientX + 12 + 'px';
      tip.style.top = e.clientY + 12 + 'px'; tip.innerHTML = `<b>@${p.owner}</b> · ${p.format || 'not extracted'}<br>`
      + `${p.plays.toLocaleString()} plays · ${p.posted_at.slice(0, 10)}${p.outlier != null ? ` · ${p.outlier}× creator median` : ''}`
      + (p.mature ? '' : '<br><i>under 3 days old: not in medians</i>'); };
    c.onmouseleave = () => tip.style.display = 'none';
    c.onclick = () => { sel = p; show(p); draw(); };
  }
}
function esc(s) { return String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c])); }
function show(p) {
  const a = p.anatomy, box = document.getElementById('card');
  if (!a) { box.innerHTML = `<h3>@${esc(p.owner)}</h3><a href="${esc(p.url)}">${esc(p.url)}</a><p class=dim>Not extracted yet (in the queue).</p>`; return; }
  box.innerHTML = `<h3>@${esc(p.owner)} · ${esc(a.format)}</h3><div class=dim>${p.plays.toLocaleString()} plays · `
    + `${p.posted_at.slice(0, 10)} · ${p.duration_s != null ? Math.round(p.duration_s) : '?'} s · <a href="${esc(p.url)}" target=_blank>open</a></div>`
    + `<p><b>Hook</b> <span class=dim>(${esc(a.hook_type)}, ${esc(a.hook_source)})</span><br>“${esc(a.hook_text)}”</p>`
    + `<p><b>Lever</b> ${esc(a.lever || '–')}${a.lever_2 && a.lever_2 !== 'none' ? ' + ' + esc(a.lever_2) : ''}${a.fear ? ' · fear: ' + esc(a.fear) : ''}</p>`
    + `<p><b>Method</b><br>${esc(a.method)}</p><table>${(a.beats || []).map(b => `<tr><td class=dim>${b.t_s}s</td>`
    + `<td class=dim>${esc(b.role)}</td><td>${esc(b.text)}</td></tr>`).join('')}</table>`
    + `<p><b>CTA</b> <span class=dim>(${esc(a.cta_type)})</span> ${esc(a.cta || '–')}<br><b>Caption</b> ${esc(a.caption_pattern)}`
    + ` · <b>speech</b> ${esc(a.speech)} · <b>flags</b> ${esc((a.flags || []).join(', ') || 'none')} · conf ${esc(a.confidence)}</p>`;
}
const pick = document.getElementById('pick');
for (const f of D.formats) { const o = document.createElement('option'); o.value = f.format;
  o.textContent = `${f.format} (n=${f.n})`; pick.appendChild(o); }
pick.onchange = () => { hi = pick.value || null; legend(); draw(); };
function legend() {
  const L = document.getElementById('legend');
  const items = hi ? [[hi, 'var(--s1)']] : D.top.map((f, i) => [f, `var(--s${i + 1})`]);
  L.innerHTML = items.map(([f, c]) => `<span><i style="background:${c}"></i>${esc(f)}</span>`).join('')
    + `<span><i style="background:var(--other)"></i>other / not extracted</span><span>small faded dot = under 3 days old</span>`;
}
legend(); draw();
"""


WINDOW_DAYS = 120  # hashtag pulls return some old hits; they would squash the recent cloud into one column


def build(home: Path, niche: str | None = None, out: Path | None = None) -> Path:
    c = store.connect(home)
    rs = rank.rows(c, niche)
    fm = rank.formats(c, niche)
    cnt = store.counter(c)
    top = [f["format"] for f in fm if f["ranked"]][:3]
    posts = [{"code": r["code"], "owner": r["owner"], "url": r["url"], "posted_at": r["posted_at"],
              "plays": r["plays"], "format": r["format"], "mature": r["mature"], "outlier": r["outlier"],
              "duration_s": r["duration_s"], "anatomy": json.loads(r["anatomy"]) if r["anatomy"] else None}
             for r in rs]
    data = {"posts": posts, "formats": fm, "top": top, "counter": cnt, "window_days": WINDOW_DAYS}
    k = cnt["by_kind"]
    title = f"Corpus · {niche or 'all niches'}"
    creators = len({r["owner"] for r in rs})
    med_all = rank.statistics.median([r["plays"] for r in rs if r["mature"]]) if any(r["mature"] for r in rs) else None
    head = (f"<div class=counter><div><b>{cnt['posts']:,}</b><span>posts</span></div>"
            f"<div><b>{creators:,}</b><span>creators</span></div>"
            f"<div><b>{len(fm)}</b><span>formats</span></div>"
            f"<div><b>{round(med_all):,}</b><span>median plays (aged 3 d+)</span></div>" if med_all is not None else "")
    head = head or "<div class=counter>"
    head += (f"<div><b>{cnt['agent_hours']:.2f}</b><span>agent-hours</span></div>"
             f"<div><b>{cnt['queue_depth']:,}</b><span>queue depth</span></div>"
             f"<div><b>{cnt['intern_tokens_out']:,}</b><span>intern tokens out</span></div>"
             f"<div><b>US${cnt['usd_spent']:.2f}</b><span>spent (Apify)</span></div></div>")
    tbl = ["<table class=fmt><tr><th>format</th><th>n</th><th>median plays</th><th>p25–p75</th>"
           "<th>median × creator</th><th>creators</th><th>last 14 d</th><th>status</th></tr>"]
    for f in fm:
        cls = "" if f["ranked"] else " class=dim"
        tbl.append(f"<tr{cls}><td>{html.escape(f['format'])}</td><td>{f['n']}</td>"
                   f"<td>{'' if f['median_plays'] is None else format(f['median_plays'], ',')}</td>"
                   f"<td>{'' if f['p25'] is None else f'{f['p25']:,}–{f['p75']:,}'}</td>"
                   f"<td>{f['median_outlier'] if f['median_outlier'] is not None else ''}</td>"
                   f"<td>{f['creators']}</td><td>{f['examples_last_14d']}</td>"
                   f"<td>{f['status'] if f['ranked'] else 'n<' + str(rank.MIN_N) + ': not ranked'}</td></tr>")
    tbl.append("</table>")
    ph = [f for f in rank.formats(c, niche, "photo") if f["n_all"]]
    if ph:
        tbl.append("<table class=fmt><tr><th>carousel / photo format</th><th>n</th><th>median likes</th>"
                   "<th>median × creator</th><th>creators</th><th>status</th></tr>")
        for f in ph:
            cls = "" if f["ranked"] else " class=dim"
            tbl.append(f"<tr{cls}><td>{html.escape(f['format'])}</td><td>{f['n']}</td>"
                       f"<td>{'' if f['median_plays'] is None else format(f['median_plays'], ',')}</td>"
                       f"<td>{f['median_outlier'] if f['median_outlier'] is not None else ''}</td>"
                       f"<td>{f['creators']}</td>"
                       f"<td>{f['status'] if f['ranked'] else 'n<' + str(rank.MIN_N) + ': not ranked'}</td></tr>")
        tbl.append("</table><p class=note>Carousels and photos have no public play count: they are ranked on likes, "
                   "in their own table, never mixed with reel plays. They are not dots on the scatter.</p>")
    lv = rank.levers(c, niche)
    if lv:
        tbl.append("<table class=fmt><tr><th>emotional lever</th><th>n</th><th>median plays</th>"
                   "<th>median × creator</th><th>most named fears</th></tr>")
        for x in lv:
            cls = "" if x["ranked"] else " class=dim"
            fears = "; ".join(f"{html.escape(f)} ({k})" for f, k in x["top_fears"])
            tbl.append(f"<tr{cls}><td>{html.escape(x['lever'])}</td><td>{x['n']}</td>"
                       f"<td>{x['median_plays']:,}</td><td>{x['median_outlier'] if x['median_outlier'] is not None else ''}"
                       f"</td><td style='text-align:left'>{fears}</td></tr>")
        tbl.append("</table>")
    lanes = " · ".join(f"{kk}: {v['done'] or 0} done, {v['queued'] or 0} queued, {v['failed'] or 0} failed, "
                       f"{v['hours']} h" for kk, v in k.items())
    doc = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>{html.escape(title)}</title>
<meta name=viewport content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><div class=viz-root>
<h1>{html.escape(title)}</h1><p class=sub>Every post a dot. Click one for its anatomy. Medians, never means; n under
{rank.MIN_N} is listed but not ranked. Updated {cnt['at']}.</p>{head}
<div class=ctl>Highlight format <select id=pick><option value="">top 3 by median</option></select></div>
<div id=legend class=legend></div>
<div class=row><div id=plot><svg id=svg viewBox="0 0 860 520" width="100%" role=img
aria-label="scatter of posts: date against plays"></svg><div id=off class=note></div></div><div id=card><p class=dim>Click a dot.</p></div></div>
{''.join(tbl)}
<p class=note>Lanes: {html.escape(lanes)}. Plays are Apify snapshots of public counts. Formats, hooks and beats are
filled by the local intern from OCR + transcript (no metrics in its prompt). Steal the pipeline, not the formats:
a format that wins on views can still fail the credibility gates.</p></div><div id=tip></div>
<script id=data type="application/json">{json.dumps(data, ensure_ascii=False).replace('</', '<\\/')}</script>
<script>{JS}</script></body></html>"""
    out = out or store.root(home) / f"corpus-{niche or 'all'}.html"
    out.write_text(doc)
    (store.root(home) / "counter.json").write_text(json.dumps(cnt, indent=1))
    return out
