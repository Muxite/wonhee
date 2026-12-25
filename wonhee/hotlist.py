"""The hot list: what is moving right now, for the morning reel cards (Muk's decision card, 2026-12-18).

Reads the automax scout DB read-only (it belongs to scout; we never write it). Two kinds of rows:

- X posts (sources named "X: ..."): title "@user: text", summary "N likes, M reposts, V views on X · ...", a
  published time. velocity = likes per hour since published / that author's median likes per hour (author needs
  >= 3 items, else the source's median). hot = velocity >= HOT_X. A new post with many likes per hour beats an old
  post with many likes, which is the point: we want what is breaking, not what was big. Only posts scout first saw in
  the last WINDOW_H hours count.
- Everything else scout triaged `read` or `try` with score >= MIN_SCORE in the last WINDOW_H hours.

Works with zero X items (the X source may not be running). Engine only: a path in, dicts out."""
from __future__ import annotations

import re
import sqlite3
import statistics
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

SCOUT_DB = Path.home() / ".local/share/automax/scout/scout.db"
HOT_X = 2.0
MIN_SCORE = 3.0
WINDOW_H = 48
MIN_AUTHOR_N = 3
FLOOR_LPH = 0.1   # a baseline of 0 likes/hour would make every like infinitely hot

_LIKES = re.compile(r"^\s*(\d+) likes, (\d+) reposts, (\S+) views on X")
_AUTHOR = re.compile(r"^@([A-Za-z0-9_]+):\s*(.*)$", re.S)


def parse_time(s: str | None) -> datetime | None:
    """ISO 8601, RFC 2822 (RSS) or X's 'Thu May 28 15:06:23 +0000 2026'."""
    if not s:
        return None
    s = s.strip()
    for f in (lambda v: datetime.fromisoformat(v.replace("Z", "+00:00")), parsedate_to_datetime,
              lambda v: datetime.strptime(v, "%a %b %d %H:%M:%S %z %Y")):
        try:
            d = f(s)
        except (ValueError, TypeError, IndexError):
            continue
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    return None


def parse_x(row: dict) -> dict | None:
    m, a = _LIKES.match(row.get("summary") or ""), _AUTHOR.match(row.get("title") or "")
    if not m or not a:
        return None
    views = m.group(3)
    return {"author": a.group(1).lower(), "text": a.group(2), "likes": int(m.group(1)), "reposts": int(m.group(2)),
            "views": int(views) if views.isdigit() else None}


def velocity(rows: list[dict], now: datetime | None = None, hot_x: float = HOT_X) -> list[dict]:
    """rows: {url, title, summary, published, source}. Returns parsed X rows with likes_per_hour, baseline, velocity
    and hot, best first. Rows without likes or a published time are dropped."""
    now = now or datetime.now(timezone.utc)
    out = []
    for r in rows:
        x, t = parse_x(r), parse_time(r.get("published"))
        if x is None or t is None:
            continue
        hours = max((now - t).total_seconds() / 3600, 1.0)   # a 5-minute-old post isn't 12x hotter than 1 h
        out.append({**r, **x, "hours": round(hours, 2), "likes_per_hour": x["likes"] / hours})
    by_author: dict[str, list[float]] = {}
    by_source: dict[str, list[float]] = {}
    for o in out:
        by_author.setdefault(o["author"], []).append(o["likes_per_hour"])
        by_source.setdefault(o.get("source") or "", []).append(o["likes_per_hour"])
    for o in out:
        a = by_author[o["author"]]
        base = statistics.median(a) if len(a) >= MIN_AUTHOR_N else statistics.median(by_source[o.get("source") or ""])
        o["baseline"] = round(max(base, FLOOR_LPH), 4)
        o["baseline_from"] = "author" if len(a) >= MIN_AUTHOR_N else "source"
        o["velocity"] = round(o["likes_per_hour"] / o["baseline"], 2)
        o["likes_per_hour"] = round(o["likes_per_hour"], 3)
        o["hot"] = o["velocity"] >= hot_x
    return sorted(out, key=lambda o: o["velocity"], reverse=True)


def _connect(path: Path) -> sqlite3.Connection | None:
    if not Path(path).exists():
        return None
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def x_items(path: Path = SCOUT_DB, hours: int = WINDOW_H) -> list[dict]:
    c = _connect(path)
    if c is None:
        return []
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    try:
        return [dict(r) for r in c.execute(
            "SELECT url, title, summary, published, source FROM item WHERE source LIKE 'X:%' AND seen >= ?", (since,))]
    finally:
        c.close()


def scout_items(path: Path = SCOUT_DB, min_score: float = MIN_SCORE, hours: int = WINDOW_H, limit: int = 20) -> list[dict]:
    """Non-X items scout's triage marked read/try with a high score."""
    import json
    c = _connect(path)
    if c is None:
        return []
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    try:
        rows = c.execute("SELECT url, title, source, lane, kind, action, score, triage, seen FROM item "
                         "WHERE source NOT LIKE 'X:%' AND action IN ('read','try') AND score >= ? AND seen >= ? "
                         "ORDER BY score DESC, seen DESC LIMIT ?", (min_score, since, limit)).fetchall()
    finally:
        c.close()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["one_line"] = json.loads(d.pop("triage") or "{}").get("one_line", "")
        except ValueError:
            d["one_line"] = ""
        out.append(d)
    return out


def hot_list(path: Path = SCOUT_DB, now: datetime | None = None) -> dict:
    xs = velocity(x_items(path), now)
    return {"x_hot": [x for x in xs if x["hot"]], "x_all": len(xs), "scout": scout_items(path)}
