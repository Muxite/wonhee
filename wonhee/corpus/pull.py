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
      run_budget_usd: 0.6    # optional: stop this niche's pull once its runs would pass this
      resnap: [1, 3, 7]      # optional: re-fetch each post once it crosses day 1, 3 and 7 after first sighting

Monthly cap (Muk 2026-12-18): Wonhee's Apify + LLM spend stays within WONHEE_MONTHLY_CAP_USD (35) a calendar month.
Every run is checked against the month's logged spend (all of corpus.db `spend`) before it starts, and skipped
(logged as `...:skipped`) if it would pass the cap.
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
MONTHLY_CAP_USD = float(os.environ.get("WONHEE_MONTHLY_CAP_USD", "35"))   # all Wonhee Apify + LLM spend a month
RESNAP_GRACE_DAYS = 2        # a missed mark is chased for 2 days, then given up (the next mark takes over)
RESNAP_MAX = 60              # posts per resnap run
ERROR_BACKOFF_H = 24         # a failed pull waits this long (or every_hours, if shorter) before the next try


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


def month_start(today: datetime | None = None) -> str:
    t = today or datetime.now(timezone.utc)
    return t.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")


def month_spent(c, today: datetime | None = None) -> float:
    """Everything Wonhee logged this calendar month: Apify pulls, resnaps and LLM calls (prefix '' = all rows)."""
    return store.spent_since(c, month_start(today), "")


def cap_allows(c, est_usd: float, cap: float | None = None, today: datetime | None = None) -> bool:
    cap = MONTHLY_CAP_USD if cap is None else cap
    return month_spent(c, today) + est_usd <= cap


def due(c, niche: str, cfg: dict) -> bool:
    """Only a pull that returned resets the clock: resnaps, cap skips and errors don't. A failed pull backs off
    ERROR_BACKOFF_H, so it is retried sooner than every_hours but never on every timer tick (errors can cost money)."""
    p = f"apify:{niche}:"
    every = float(cfg.get("every_hours", 24))
    ok = c.execute("SELECT MAX(at) FROM spend WHERE what LIKE ? AND what NOT IN (?,?,?)",
                   (p + "%", p + "resnap", p + "skipped", p + "error")).fetchone()[0]
    err = c.execute("SELECT MAX(at) FROM spend WHERE what = ? AND COALESCE(note, '') NOT LIKE 'resnap:%'",
                    (p + "error",)).fetchone()[0]

    def waited(at: str | None, hours: float) -> bool:
        return not at or (datetime.now(timezone.utc) - datetime.fromisoformat(at)).total_seconds() / 3600 >= hours
    return waited(ok, every) and waited(err, min(ERROR_BACKOFF_H, every))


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
        run_budget = float(cfg.get("run_budget_usd") or 0)
        spent_here = 0.0
        for label, actor, run_input, max_items in runs:
            left = budget_left(c)
            est = max_items / 1000 * PRICE_PER_1K
            if not cap_allows(c, est):
                log(f"corpus pull {name} {label}: month spend US${month_spent(c):.2f} + est US${est:.3f} would pass "
                    f"the US${MONTHLY_CAP_USD:g} monthly cap, skipping")
                store.add_spend(c, f"apify:{name}:skipped", 0.0, 0, f"{label} monthly cap")
                break
            if run_budget and spent_here + est > run_budget:
                log(f"corpus pull {name} {label}: run budget US${run_budget:g} reached (spent US${spent_here:.3f})")
                store.add_spend(c, f"apify:{name}:skipped", 0.0, 0, f"{label} run budget")
                break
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
            spent_here += usd
            new, snaps = _ingest(c, name, items, label)
            store.add_spend(c, f"apify:{name}:{actor.split('/')[-1]}", usd, len(items), label)
            tot_new, tot_snap = tot_new + new, tot_snap + snaps
            log(f"corpus pull {name} {label}: {len(items)} items, {new} new, US${usd:.4f}")
        out[name] = {"new": tot_new, "snapshots": tot_snap, "budget_left": budget_left(c)}
    return out


# ---- day 1 / 3 / 7 re-snapshots -----------------------------------------------------------------------------------

def _dt(s: str) -> datetime:
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def resnap_mark(first_seen: str, observed: list[str], now: datetime, marks=(1, 3, 7),
                grace_days: float = RESNAP_GRACE_DAYS) -> int | None:
    """The day mark this post is due a snapshot for, or None. Due = the post has crossed `mark` days since first
    sighting, is still inside mark + grace, and has no snapshot at or after first_seen + mark."""
    fs = _dt(first_seen)
    age = (now - fs).total_seconds() / 86400
    for m in sorted(marks, reverse=True):
        if age < m:
            continue
        if age > m + grace_days:
            return None
        at = fs + timedelta(days=m)
        return None if any(_dt(o) >= at for o in observed) else m
    return None


def resnap_due(c, niche: str, marks=(1, 3, 7), now: datetime | None = None) -> list[tuple[str, str, int]]:
    """(code, url, mark) for this niche's posts due a day-N snapshot, oldest mark first."""
    now = now or datetime.now(timezone.utc)
    oldest = (now - timedelta(days=max(marks) + RESNAP_GRACE_DAYS + 1)).isoformat(timespec="seconds")
    out = []
    for r in c.execute("SELECT code, url, first_seen FROM post WHERE niche=? AND first_seen >= ?", (niche, oldest)):
        obs = [x[0] for x in c.execute("SELECT observed_at FROM snapshot WHERE code=?", (r["code"],))]
        m = resnap_mark(r["first_seen"], obs, now, marks)
        if m is not None:
            out.append((r["code"], r["url"], m))
    return sorted(out, key=lambda x: x[2])


def resnap(home: Path, niche: str | None = None, *, apify=None, log=print, now: datetime | None = None) -> dict:
    """Re-fetch posts that crossed day 1, 3 or 7 (niches with `resnap:` set). One instagram-scraper run per niche on
    the post URLs; every row it returns is a snapshot. Monthly cap and the Apify cycle cap apply."""
    c = store.connect(home)
    niches = load_niches(home)
    if niche:
        niches = {niche: niches[niche]}
    out = {}
    for name, cfg in niches.items():
        marks = tuple(int(x) for x in (cfg.get("resnap") or ()))
        if not marks:
            continue
        due_posts = resnap_due(c, name, marks, now)[:RESNAP_MAX]
        if not due_posts:
            out[name] = {"due": 0}
            continue
        est = len(due_posts) / 1000 * PRICE_PER_1K
        if not cap_allows(c, est) or budget_left(c) < est:
            log(f"corpus resnap {name}: {len(due_posts)} due, est US${est:.3f} over the monthly or cycle cap, skipping")
            store.add_spend(c, f"apify:{name}:skipped", 0.0, 0, f"resnap {len(due_posts)} cap")
            out[name] = {"due": len(due_posts), "skipped": "cap"}
            continue
        if apify is None:
            tok = os.environ.get("APIFY_API_KEY")
            if not tok:
                raise RuntimeError("APIFY_API_KEY not set")
            apify = LiveApify(tok, PRICE_PER_1K)
        label = "resnap:" + ",".join(f"d{m}" for m in sorted({d[2] for d in due_posts}))
        try:
            items, usd = apify.run(ACTOR_SCRAPER, {"directUrls": [u for _, u, _ in due_posts], "resultsType": "posts",
                                                   "resultsLimit": 1, "addParentData": False},
                                   max_total_charge_usd=est * 1.5, max_items=len(due_posts))
        except Exception as e:  # noqa: BLE001 - record and move on
            usd = float(getattr(e, "cost_usd", 0.0))
            store.add_spend(c, f"apify:{name}:error", usd, 0, f"{label}: {str(e)[:200]}")
            log(f"corpus resnap {name}: {e}")
            out[name] = {"due": len(due_posts), "error": str(e)[:200]}
            continue
        _, snaps = _ingest(c, name, items, label)
        store.add_spend(c, f"apify:{name}:resnap", usd, len(items), label)
        log(f"corpus resnap {name}: {len(due_posts)} due, {len(items)} items, {snaps} snapshots, US${usd:.4f}")
        out[name] = {"due": len(due_posts), "items": len(items), "snapshots": snaps, "usd": round(usd, 4)}
    return out
