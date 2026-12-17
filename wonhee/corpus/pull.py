"""Pull a niche from Apify on a schedule: every pull is a fresh metric snapshot of what it returns.

Apify, not Muk's Instagram session: Apify's own scrapers take the login and rate-limit risk, so no account of ours
can be flagged. The free plan gives US$5 a cycle (~2,100 reels at US$2.30/1k); `cycle_cap_usd` keeps us under it.

niches.yaml (data/corpus/niches.yaml):

    cs-tech:
      accounts: [talhaxcodes, vik.talks.tech]
      hashtags: [computerscience, softwareengineer]
      per_account: 30        # newest reels per account per pull
      per_hashtag: 40
      days: 60               # only posts newer than this
      every_hours: 24        # pull cadence
      posts_per_account: 10  # optional: newest feed posts (carousels, photos) per account; the reel scraper skips them
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from wonhee.corpus import store
from wonhee.sources.apify import ACTOR_HASHTAG, ACTOR_REELS, ACTOR_SCRAPER, LiveApify, hashtag_input, parse_item, profiles_input

PRICE_PER_1K = 2.30          # apify/instagram-reel-scraper list price, 2026-12 (pay per result)
CYCLE_CAP_USD = float(os.environ.get("WONHEE_CORPUS_APIFY_CAP", "4.50"))  # free plan credit is US$5 a cycle
CHUNK = 5                    # accounts per actor run: a failed run loses little


def niches_path(home: Path) -> Path:
    return store.root(home) / "niches.yaml"


def load_niches(home: Path) -> dict:
    p = niches_path(home)
    return yaml.safe_load(p.read_text()) or {} if p.exists() else {}


def cycle_start(today: datetime | None = None) -> str:
    """Apify's usage cycle for this account starts on the 15th (seen 2026-12-16: 12-15 -> 01-14)."""
    t = today or datetime.now(timezone.utc)
    start = t.replace(day=15, hour=0, minute=0, second=0, microsecond=0)
    if t.day < 15:
        start = (start - timedelta(days=20)).replace(day=15)
    return start.isoformat(timespec="seconds")


def budget_left(c) -> float:
    return round(CYCLE_CAP_USD - store.spent_since(c, cycle_start()), 4)


def due(c, niche: str, cfg: dict) -> bool:
    last = c.execute("SELECT MAX(at) FROM spend WHERE what LIKE ?", (f"apify:{niche}:%",)).fetchone()[0]
    if not last:
        return True
    age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).total_seconds() / 3600
    return age_h >= float(cfg.get("every_hours", 24))


def _ingest(c, niche: str, items: list[dict], source: str) -> tuple[int, int]:
    new = snaps = 0
    seen = store.now()
    for it in items:
        r = parse_item(it)
        if r is None:
            continue
        dur = it.get("videoDuration")
        cur = c.execute(
            "INSERT OR IGNORE INTO post(code, niche, owner, url, posted_at, caption, hashtags, post_type, video_url, "
            "duration_s, audio, first_seen, source, raw) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.external_id, niche, r.owner_handle, r.url, r.posted_at, r.caption, store.j(r.hashtags), r.post_type,
             r.video_url, float(dur) if dur else None,
             " - ".join(x for x in (r.audio_artist, r.audio_title) if x) or None, seen, source,
             store.j({**{k: it.get(k) for k in ("ownerFullName", "productType", "isSponsored")},
                     "children": r.children})))
        if cur.rowcount:
            new += 1
            store.enqueue(c, "prep", r.external_id)
        elif r.video_url:  # CDN links expire: keep the freshest one for prep
            c.execute("UPDATE post SET video_url=? WHERE code=?", (r.video_url, r.external_id))
        if r.plays is not None or r.likes is not None:
            c.execute("INSERT OR IGNORE INTO snapshot VALUES (?,?,?,?,?,?)",
                      (r.external_id, seen, r.plays, r.likes, r.comments, r.shares))
            snaps += 1
    return new, snaps


def pull(home: Path, niche: str | None = None, *, force: bool = False, apify=None, log=print) -> dict:
    c = store.connect(home)
    niches = load_niches(home)
    if niche:
        niches = {niche: niches[niche]}
    if apify is None:
        tok = os.environ.get("APIFY_API_KEY")
        if not tok:
            raise RuntimeError("APIFY_API_KEY not set")
        apify = LiveApify(tok, PRICE_PER_1K)
    out = {}
    for name, cfg in niches.items():
        if not force and not due(c, name, cfg):
            out[name] = "not due"
            continue
        newer = (datetime.now(timezone.utc) - timedelta(days=int(cfg.get("days", 60)))).date().isoformat()
        runs = []
        accts = list(cfg.get("accounts") or [])
        for i in range(0, len(accts), CHUNK):
            chunk = accts[i:i + CHUNK]
            runs.append((f"acct:{','.join(chunk)}", ACTOR_REELS,
                         profiles_input(chunk, newer, int(cfg.get("per_account", 30))),
                         len(chunk) * int(cfg.get("per_account", 30))))
        ppa = int(cfg.get("posts_per_account", 0))
        for i in range(0, len(accts), CHUNK) if ppa else ():
            chunk = accts[i:i + CHUNK]
            runs.append((f"posts:{','.join(chunk)}", ACTOR_SCRAPER,
                         {"directUrls": [f"https://www.instagram.com/{h.lstrip('@')}/" for h in chunk],
                          "resultsType": "posts", "resultsLimit": ppa, "onlyPostsNewerThan": newer,
                          "addParentData": False}, len(chunk) * ppa))
        for tag in cfg.get("hashtags") or []:
            runs.append((f"tag:{tag}", ACTOR_HASHTAG, hashtag_input([tag], int(cfg.get("per_hashtag", 40))),
                         int(cfg.get("per_hashtag", 40))))
        tot_new = tot_snap = 0
        for label, actor, run_input, max_items in runs:
            left = budget_left(c)
            est = max_items / 1000 * PRICE_PER_1K
            if left < est:
                log(f"corpus pull {name} {label}: budget left US${left} < est US${est:.3f}, stopping")
                store.add_spend(c, f"apify:{name}:skipped", 0.0, 0, f"{label} budget")
                break
            try:
                items, usd = apify.run(actor, run_input, max_total_charge_usd=min(left, est * 1.5),
                                       max_items=max_items)
            except Exception as e:  # noqa: BLE001 - record and move on; the next pull retries
                usd = float(getattr(e, "cost_usd", 0.0))
                store.add_spend(c, f"apify:{name}:error", usd, 0, f"{label}: {str(e)[:200]}")
                log(f"corpus pull {name} {label}: {e}")
                continue
            new, snaps = _ingest(c, name, items, label)
            store.add_spend(c, f"apify:{name}:{actor.split('/')[-1]}", usd, len(items), label)
            tot_new, tot_snap = tot_new + new, tot_snap + snaps
            log(f"corpus pull {name} {label}: {len(items)} items, {new} new, US${usd:.4f}")
        out[name] = {"new": tot_new, "snapshots": tot_snap, "budget_left": budget_left(c)}
    return out
