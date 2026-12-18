"""The component table: reel parts with their anchor. Plain SQL; measuring and copying files happen in the service."""
from __future__ import annotations

import sqlite3

from wonhee.clock import now_iso
from wonhee.db.connect import tx

COLS = ("name", "kind", "path", "sha256", "duration", "anchor_name", "anchor_t", "audio_role", "tags", "credit",
        "source_url", "notes", "atlas_json", "added_at")


def put(conn: sqlite3.Connection, row: dict) -> None:
    row = {**row, "added_at": row.get("added_at") or now_iso()}
    with tx(conn):
        conn.execute(f"INSERT OR REPLACE INTO component({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})",
                     [row.get(c) for c in COLS])


def get(conn: sqlite3.Connection, name: str) -> dict | None:
    r = conn.execute(f"SELECT {','.join(COLS)} FROM component WHERE name = ?", (name,)).fetchone()
    return dict(zip(COLS, r)) if r else None


def all_(conn: sqlite3.Connection, kind: str | None = None) -> list[dict]:
    q = f"SELECT {','.join(COLS)} FROM component" + (" WHERE kind = ?" if kind else "") + " ORDER BY kind, name"
    return [dict(zip(COLS, r)) for r in conn.execute(q, (kind,) if kind else ())]


def search(conn: sqlite3.Connection, query: str, kind: str | None = None) -> list[tuple[float, dict]]:
    """Word overlap with name, tags, notes and anchor; best first. Embedding search can replace this when the library
    is big enough to need it."""
    words = {w for w in query.lower().replace(",", " ").split() if len(w) > 1}
    out = []
    for c in all_(conn, kind):
        hay = " ".join(str(c[k] or "") for k in ("name", "tags", "notes", "anchor_name", "kind")).lower()
        hay = hay.replace("_", " ").replace("-", " ").replace(",", " ")
        score = sum(1.0 for w in words if w in hay.split()) + sum(0.4 for w in words if w in hay and w not in hay.split())
        if score:
            out.append((score / max(1, len(words)), c))
    return sorted(out, key=lambda x: -x[0])
