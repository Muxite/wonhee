"""Format clusters ranked by median with n, format dating, ledger priors, and top-decile anatomy cards.

Honesty rules, enforced here so no caller can skip them:
- median, never mean (one viral post drags a mean; JEV's 839 median is the tell that most of a campaign flopped);
- every number carries its n; n < MIN_N is listed but never ranked;
- posts younger than MIN_AGE_DAYS are left out of medians (still growing);
- `outlier` = a post's plays / its creator's median plays in the corpus (needs 3+ posts from that creator), so a
  format isn't "winning" because big accounts happen to use it."""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from wonhee.corpus import store

MIN_N = 5
MIN_AGE_DAYS = 3
PROMOTE_AT = 3


def _age_days(posted_at: str | None, now: datetime) -> float | None:
    if not posted_at:
        return None
    return (now - datetime.fromisoformat(posted_at)).total_seconds() / 86400


def rows(c, niche: str | None = None, kind: str = "reel") -> list[dict]:
    """One row per post of one kind with its latest snapshot and anatomy (if any). kind="reel": the metric is plays.
    kind="photo" (carousels and single photos have no public play count): the metric is likes, carried in the same
    "plays" key with metric="likes" so every rule below applies unchanged. The two are never mixed in one median."""
    q = ("SELECT p.code, p.niche, p.owner, p.url, p.posted_at, p.post_type, p.duration_s, p.caption, "
         "s.plays, s.likes, s.comments, s.shares, s.observed_at, a.json AS anatomy, a.format, a.hook_type "
         "FROM post p LEFT JOIN snapshot s ON s.code = p.code AND s.observed_at = "
         "(SELECT MAX(observed_at) FROM snapshot WHERE code = p.code) LEFT JOIN anatomy a ON a.code = p.code")
    args: tuple = ()
    if niche:
        q += " WHERE p.niche = ?"
        args = (niche,)
    now = datetime.now(timezone.utc)
    out = [dict(r) for r in c.execute(q, args)]
    out = [r for r in out if (r["post_type"] == "Video") == (kind == "reel")]
    for r in out:
        r["metric"] = "plays" if kind == "reel" else "likes"
        if kind != "reel":
            r["plays"] = r["likes"]
    by_owner: dict[str, list[int]] = defaultdict(list)
    for r in out:
        r["age_days"] = _age_days(r["posted_at"], now)
        r["mature"] = r["age_days"] is not None and r["age_days"] >= MIN_AGE_DAYS and r["plays"] is not None
        if r["mature"]:
            by_owner[r["owner"]].append(r["plays"])
    med = {o: statistics.median(v) for o, v in by_owner.items() if len(v) >= 3}
    for r in out:
        m = med.get(r["owner"])
        r["owner_median"] = m
        r["outlier"] = round(r["plays"] / m, 3) if r["mature"] and m else None
    return out


def _q(v: list[float], q: float) -> float:
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def formats(c, niche: str | None = None, kind: str = "reel") -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows(c, niche, kind):
        if r["format"]:
            by[r["format"]].append(r)
    out = []
    for f, rs in by.items():
        mat = [r for r in rs if r["mature"]]
        plays = [r["plays"] for r in mat]
        outl = [r["outlier"] for r in mat if r["outlier"] is not None]
        recent = [r for r in rs if r["age_days"] is not None and r["age_days"] <= 14]
        last30 = [r for r in rs if r["age_days"] is not None and r["age_days"] <= 30]
        rec_out = [r["outlier"] for r in recent if r["outlier"] is not None]
        if len(mat) < MIN_N:
            status = "unknown"
        elif not last30:
            status = "dead"
        elif len(recent) >= 3 and rec_out and statistics.median(rec_out) < 0.7:
            status = "cooling"
        elif recent:
            status = "alive"
        else:
            status = "cooling"
        out.append({"format": f, "n": len(mat), "n_all": len(rs), "creators": len({r["owner"] for r in rs}),
                    "median_plays": round(statistics.median(plays)) if plays else None,
                    "p25": round(_q(plays, .25)) if plays else None, "p75": round(_q(plays, .75)) if plays else None,
                    "median_outlier": round(statistics.median(outl), 2) if outl else None, "n_outlier": len(outl),
                    "examples_last_14d": len(recent), "status": status, "ranked": len(mat) >= MIN_N})
    out.sort(key=lambda d: (not d["ranked"], -(d["median_plays"] or 0)))
    return out


def levers(c, niche: str | None = None, kind: str = "reel") -> list[dict]:
    """The psychology cut: median plays and outlier by emotional lever, with n (same rules as formats)."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows(c, niche, kind):
        if r["anatomy"] and r["mature"]:
            by[json.loads(r["anatomy"]).get("lever") or "none"].append(r)
    out = []
    for lv, rs in by.items():
        outl = [r["outlier"] for r in rs if r["outlier"] is not None]
        fears = Counter(json.loads(r["anatomy"]).get("fear") for r in rs if json.loads(r["anatomy"]).get("fear"))
        out.append({"lever": lv, "n": len(rs), "median_plays": round(statistics.median(r["plays"] for r in rs)),
                    "median_outlier": round(statistics.median(outl), 2) if outl else None,
                    "ranked": len(rs) >= MIN_N, "top_fears": fears.most_common(5)})
    out.sort(key=lambda d: (not d["ranked"], -(d["median_outlier"] or 0), -d["median_plays"]))
    return out


def promote(c) -> list[str]:
    """A proposed 'new:' format used by PROMOTE_AT+ posts joins the catalog, and those posts are relabelled."""
    cnt = Counter(r["format"] for r in c.execute("SELECT format FROM anatomy WHERE format LIKE 'new:%'"))
    done = []
    for f, n in cnt.items():
        if n < PROMOTE_AT:
            continue
        name = f.removeprefix("new:")
        defs = [json.loads(r["json"]).get("format_new_definition") for r in
                c.execute("SELECT json FROM anatomy WHERE format=?", (f,))]
        d = Counter(x for x in defs if x).most_common(1)
        c.execute("INSERT OR IGNORE INTO format VALUES (?,?,?,?)", (name, d[0][0] if d else name, "promoted",
                                                                   store.now()))
        c.execute("UPDATE anatomy SET format=? WHERE format=?", (name, f))
        done.append(name)
    return done


def priors(home: Path, c) -> dict:
    """Base rates per format, for the prediction ledger: a draft in format X starts from X's median."""
    out = {"generated": store.now(), "rule": f"median plays of posts aged >= {MIN_AGE_DAYS} d; ranked only at n >= "
                                              f"{MIN_N}; outlier = plays / creator median", "niches": {}}
    niches = [r[0] for r in c.execute("SELECT DISTINCT niche FROM post")]
    for n in niches:
        out["niches"][n] = {f["format"]: f for f in formats(c, n)}
        out.setdefault("niches_photo_likes", {})[n] = {f["format"]: f for f in formats(c, n, "photo")}
        out.setdefault("levers", {})[n] = levers(c, n)
    p = store.root(home) / "priors.json"
    p.write_text(json.dumps(out, indent=1))
    return out


def prior_for(home: Path, fmt: str, niche: str | None = None) -> dict:
    """The block a content card can carry: the base rate and the card's FreshEvidence fields."""
    p = store.root(home) / "priors.json"
    if not p.exists():
        raise FileNotFoundError("no priors yet: run `wonhee corpus rank`")
    data = json.loads(p.read_text())["niches"]
    pool = [data[niche]] if niche else list(data.values())
    hit = next((d[fmt] for d in pool if fmt in d), None)
    if hit is None:
        return {"format": fmt, "n": 0, "fresh_evidence": {"format_examples_last_14d": 0, "format_status": "unknown"},
                "note": "format not in the corpus: no base rate"}
    return {**hit, "fresh_evidence": {"format_examples_last_14d": hit["examples_last_14d"],
                                      "format_status": hit["status"]}}


def card_md(r: dict, a: dict) -> str:
    lines = [f"# {r['owner']} · {a.get('format')} · {r['plays']:,} {r.get('metric', 'plays')}" if r.get("plays") is not None
             else f"# {r['owner']} · {a.get('format')}",
             "", f"{r['url']} · posted {str(r['posted_at'])[:10]} · {r.get('duration_s') or '?'} s · "
             f"outlier {r.get('outlier')}x creator median ({r.get('owner_median')})", "",
             f"**Hook** ({a.get('hook_type')}, {a.get('hook_source')}): \"{a.get('hook_text')}\"", "",
             f"**Lever:** {a.get('lever', '-')}{' + ' + a['lever_2'] if a.get('lever_2') not in (None, 'none') else ''}"
             f"{' (fear: ' + a['fear'] + ')' if a.get('fear') else ''}", "",
             f"**Method:** {a.get('method')}", "", "| s | role | beat |", "|---|---|---|"]
    lines += [f"| {b['t_s']:g} | {b['role']} | {b['text']} |" for b in a.get("beats") or []]
    lines += ["", f"**CTA** ({a.get('cta_type')}): {a.get('cta') or '-'}  ", f"**Caption pattern:** "
              f"{a.get('caption_pattern')} · speech {a.get('speech')} · on-screen text {a.get('on_screen_text')}"
              f" · flags {', '.join(a.get('flags') or []) or 'none'} · confidence {a.get('confidence')}", "",
              "_Extracted by the local intern from OCR + transcript; check the post before quoting it._", ""]
    return "\n".join(lines)


def cards(home: Path, c, *, decile: float = 0.9, export: Path | None = None) -> list[Path]:
    """Top decile by outlier ratio (fallback: plays) per niche, each written as an anatomy card."""
    out_dir = store.root(home) / "cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for n in [r[0] for r in c.execute("SELECT DISTINCT niche FROM post")]:
        for kind in ("reel", "photo"):
            rs = [r for r in rows(c, n, kind) if r["mature"] and r["anatomy"]]
            if len(rs) < 10:
                continue
            use_outlier = sum(r["outlier"] is not None for r in rs) >= 10
            key = (lambda r: r["outlier"]) if use_outlier else (lambda r: r["plays"])
            rs = [r for r in rs if key(r) is not None]
            cut = _q([key(r) for r in rs], decile)
            for r in rs:
                if key(r) >= cut:
                    p = out_dir / f"{n}-{r['code']}.md"
                    p.write_text(card_md(r, json.loads(r["anatomy"])))
                    written.append(p)
    if export:
        export.mkdir(parents=True, exist_ok=True)
        for p in written:
            (export / p.name).write_text(p.read_text())
    return written


def fresh_since(c, days: int = 7) -> int:
    cut = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    return c.execute("SELECT COUNT(*) FROM post WHERE first_seen >= ?", (cut,)).fetchone()[0]
