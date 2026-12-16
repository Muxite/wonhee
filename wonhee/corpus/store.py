"""corpus.db: posts, metric snapshots, prep, anatomy, the format catalog, the work queue (which is also the
agent-hours counter) and spend. Its own SQLite file so it never collides with wonhee.db migrations."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS post (
  code TEXT PRIMARY KEY, niche TEXT NOT NULL, owner TEXT NOT NULL, url TEXT NOT NULL, posted_at TEXT,
  caption TEXT, hashtags TEXT, post_type TEXT, video_url TEXT, duration_s REAL, audio TEXT,
  first_seen TEXT NOT NULL, source TEXT, raw TEXT);
CREATE INDEX IF NOT EXISTS post_niche ON post(niche);
CREATE INDEX IF NOT EXISTS post_owner ON post(owner);
CREATE TABLE IF NOT EXISTS snapshot (
  code TEXT NOT NULL REFERENCES post(code), observed_at TEXT NOT NULL,
  plays INTEGER, likes INTEGER, comments INTEGER, shares INTEGER, PRIMARY KEY (code, observed_at));
CREATE TABLE IF NOT EXISTS prep (
  code TEXT PRIMARY KEY REFERENCES post(code), dir TEXT, frames INTEGER, ocr TEXT, transcript TEXT, lang TEXT,
  seconds REAL, updated TEXT);
CREATE TABLE IF NOT EXISTS anatomy (
  code TEXT PRIMARY KEY REFERENCES post(code), json TEXT NOT NULL, format TEXT, hook_type TEXT, model TEXT,
  seconds REAL, tokens_in INTEGER, tokens_out INTEGER, schema_v INTEGER, created TEXT);
CREATE TABLE IF NOT EXISTS format (
  name TEXT PRIMARY KEY, definition TEXT NOT NULL, origin TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS work (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, code TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
  priority INTEGER NOT NULL DEFAULT 5, attempts INTEGER NOT NULL DEFAULT 0, enqueued TEXT NOT NULL,
  started TEXT, finished TEXT, seconds REAL, worker TEXT, note TEXT, UNIQUE (kind, code));
CREATE INDEX IF NOT EXISTS work_q ON work(kind, state, priority, id);
CREATE TABLE IF NOT EXISTS spend (at TEXT NOT NULL, what TEXT NOT NULL, usd REAL NOT NULL, items INTEGER, note TEXT);
"""

MAX_ATTEMPTS = 3


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def root(home: Path) -> Path:
    return Path(home) / "corpus"


def connect(home: Path) -> sqlite3.Connection:
    r = root(home)
    r.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(r / "corpus.db", timeout=60, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=60000")
    c.executescript(SCHEMA)
    return c


# ---- queue --------------------------------------------------------------------------------------------------------

def enqueue(c: sqlite3.Connection, kind: str, code: str, priority: int = 5, *, redo: bool = False) -> bool:
    if redo:
        cur = c.execute("INSERT INTO work(kind, code, priority, enqueued) VALUES (?,?,?,?) ON CONFLICT(kind, code) "
                        "DO UPDATE SET state='queued', attempts=0, priority=excluded.priority, note=NULL",
                        (kind, code, priority, now()))
    else:
        cur = c.execute("INSERT OR IGNORE INTO work(kind, code, priority, enqueued) VALUES (?,?,?,?)",
                        (kind, code, priority, now()))
    return cur.rowcount > 0


def claim(c: sqlite3.Connection, kind: str, worker: str) -> sqlite3.Row | None:
    c.execute("BEGIN IMMEDIATE")
    try:
        row = c.execute("SELECT * FROM work WHERE kind=? AND state='queued' ORDER BY priority, id LIMIT 1",
                        (kind,)).fetchone()
        if row:
            c.execute("UPDATE work SET state='running', started=?, worker=?, attempts=attempts+1 WHERE id=?",
                      (now(), worker, row["id"]))
        c.execute("COMMIT")
    except BaseException:
        c.execute("ROLLBACK")
        raise
    return row


def finish(c: sqlite3.Connection, wid: int, seconds: float, ok: bool, note: str = "") -> None:
    if ok:
        c.execute("UPDATE work SET state='done', finished=?, seconds=COALESCE(seconds,0)+?, note=? WHERE id=?",
                  (now(), round(seconds, 2), note[:500] or None, wid))
        return
    a = c.execute("SELECT attempts FROM work WHERE id=?", (wid,)).fetchone()["attempts"]
    state = "failed" if a >= MAX_ATTEMPTS else "queued"
    c.execute("UPDATE work SET state=?, finished=?, seconds=COALESCE(seconds,0)+?, note=? WHERE id=?",
              (state, now(), round(seconds, 2), note[:500], wid))


def requeue_stale(c: sqlite3.Connection, older_than_s: int = 3 * 3600) -> int:
    """Rows left 'running' by a killed worker go back on the queue."""
    cutoff = datetime.fromtimestamp(time.time() - older_than_s, timezone.utc).isoformat(timespec="seconds")
    return c.execute("UPDATE work SET state='queued' WHERE state='running' AND started < ?", (cutoff,)).rowcount


def counter(c: sqlite3.Connection) -> dict:
    """The deadpan counter: agent-hours spent, queue depth, posts, spend. Exact numbers."""
    k = {r["kind"]: dict(r) for r in c.execute(
        "SELECT kind, SUM(state='queued') queued, SUM(state='running') running, SUM(state='done') done, "
        "SUM(state='failed') failed, ROUND(COALESCE(SUM(seconds),0)/3600.0, 3) hours FROM work GROUP BY kind")}
    posts = c.execute("SELECT COUNT(*) FROM post").fetchone()[0]
    snaps = c.execute("SELECT COUNT(*) FROM snapshot").fetchone()[0]
    anat = c.execute("SELECT COUNT(*) FROM anatomy").fetchone()[0]
    usd = c.execute("SELECT ROUND(COALESCE(SUM(usd),0), 4) FROM spend").fetchone()[0]
    tok = c.execute("SELECT COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0) FROM anatomy").fetchone()
    return {"at": now(), "posts": posts, "snapshots": snaps, "anatomies": anat, "usd_spent": usd,
            "agent_hours": round(sum(v["hours"] or 0 for v in k.values()), 3),
            "queue_depth": int(sum((v["queued"] or 0) + (v["running"] or 0) for v in k.values())),
            "intern_tokens_in": tok[0], "intern_tokens_out": tok[1], "by_kind": k}


def spent_since(c: sqlite3.Connection, since_iso: str, what_prefix: str = "apify") -> float:
    return float(c.execute("SELECT COALESCE(SUM(usd),0) FROM spend WHERE at >= ? AND what LIKE ?",
                           (since_iso, what_prefix + "%")).fetchone()[0])


def add_spend(c: sqlite3.Connection, what: str, usd: float, items: int, note: str = "") -> None:
    c.execute("INSERT INTO spend VALUES (?,?,?,?,?)", (now(), what, round(usd, 5), items, note))


def j(v) -> str:
    return json.dumps(v, ensure_ascii=False)
