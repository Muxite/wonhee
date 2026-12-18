"""ready: the daily one-tap pack of finished, unposted posts, each with its files, caption, hashtags, slot and prediction.

Why it exists: Muk holds finished reels in inventory and posts by hand in a lull (docs/taste/MUK.md). The 2026-12-18
decision card made that a daily routine: "agents prepare file, caption, hashtags and slot in Drive each day; you post by
hand". This module builds that pack. It never posts anywhere; the only write outside data/ is the pack folder on Drive,
done by the caller through scripts/drive_safe.py.

The prediction written next to each item is honest about how little it rests on: a bucket's point is the median of the
registry rows it cites and the range their min..max, and n is printed with it. Most buckets are n < 5, so a prediction
here is a written guess to be scored, not a forecast. Scoring reads a postgame snapshot (wonhee/postgame.py).

Engine only: files in, text and files out, no DB. Unknowns are None (empty in the CSV), never 0. Design: DESIGN.md
Stage 6 "Ready pack"; how-to docs/production/ready.md."""
from __future__ import annotations

import csv
import json
import re
import statistics
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

ET = ZoneInfo("America/New_York")
SLOT_TIME = time(10, 0)          # owner note in the registry (2026-11-10): about 10 AM Eastern helps Canadian traction
DRIVE_DIR = "ready-to-post"
# No hashtag rule exists in the docs; the one recorded post with hashtags (#14, docs/production/references.md) used 5.
HASHTAGS = ["#softwareengineering", "#programming", "#coding", "#computerscience", "#techhumor"]

# The rows each bucket's prediction rests on, copied from docs/postgame/REGISTRY.md (private) and the larp-economy report
# with the day the number was read. (label, views, follows); None = not recorded. Add a row when a post's PGA lands.
BASIS: dict[str, dict] = {
    "meme_reel": {
        "rows": [("2026-11-10 last day of claude max (day 6)", 5939, 0),
                 ("2026-11-11 workin on a weekend (day 7)", 4457, 3),
                 ("2026-11-20 gta6 twin (day 9)", 3986, 0),
                 ("2026-11-30 twin supabase (day 6)", 2448, None),
                 ("2026-12-02 wakeup gemini (day 4)", 2989, None)],
        "note": "recent meme/codesweat reels with recorded views; the ER reel (2026-11-30, 6.3K likes, views not "
                "recorded) and the plane skit (1.64M) are tails this range does not cover",
    },
    "carousel": {
        "rows": [("2026-12-03 docker wrapped carousel (day 3)", 1206, None)],
        "note": "one carousel with recorded views; 'what i eat' and 'monday to sunday' have likes only",
    },
    "photo": {
        "rows": [("2025-2026 photo posts 5, 7, 9, 10 (low)", 60, None), ("2025-2026 photo posts 5, 7, 9, 10 (high)", 122, None)],
        "n": 4,
        "note": "registry gives only the 60-122 plays range of the four old photo posts (rows = its two ends)",
    },
}
# Follows per 1K views when a bucket has fewer than 2 rows with follows: the relief/meme baseline
# (audience_card.BASELINES, larp-economy report § 9.1, account level), never the personal-serial 3.4.
MEME_FOLLOWS_PER_1K = 0.14

PRED_COLUMNS = ["item", "predicted_at", "slot", "format", "bucket", "views_point", "views_low", "views_high",
                "follows_per_1k_point", "follows_per_1k_low", "follows_per_1k_high", "basis", "basis_n", "note",
                "snapshot", "scored_at", "actual_views", "actual_follows", "actual_follows_per_1k", "views_in_range",
                "views_error_pct"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Item(_M):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    title: str
    format: Literal["reel", "carousel", "photo"] = "reel"
    bucket: Literal["meme_reel", "carousel", "photo"] = "meme_reel"
    drive: str = Field(description="folder under Drive content/ that holds outputs/vN")
    version: str | None = Field(None, description="pin an outputs/ folder (e.g. v7); default the newest vN")
    files: list[str] = Field(default_factory=list, description="explicit file names in the version folder")
    status: Literal["ready", "posted", "reported_posted", "held"] = "ready"
    posted: str | None = None
    caption: str | None = None
    caption_source: str | None = None
    project: str | None = Field(None, description="data/projects/<name> whose STATUS.md holds the caption")
    stale_after: date | None = Field(None, description="the hook goes stale after this day: slot it first")
    rank: int = 50
    why: str = ""
    note: str = ""


class Catalog(_M):
    items: list[Item]


def load_catalog(path: Path) -> Catalog:
    return Catalog.model_validate_json(path.read_text())


def save_catalog(cat: Catalog, path: Path) -> None:
    path.write_text(cat.model_dump_json(indent=1, exclude_defaults=False) + "\n")


# ---- files on Drive ----------------------------------------------------------------------------------------------

_VER = re.compile(r"^v(\d+)([a-z]?)$")


def latest_version(outputs: Path) -> str | None:
    """The newest outputs/vN folder by number (v10 after v9; v13b after v13); None when there is none."""
    if not outputs.is_dir():
        return None
    vs = [(int(m[1]), m[2], d.name) for d in outputs.iterdir() if d.is_dir() and (m := _VER.match(d.name))]
    return max(vs)[2] if vs else None


def resolve_files(content: Path, item: Item) -> dict:
    """Drive paths (relative to content/, as Muk sees them) of the item's blank, preview and slides."""
    out = content / item.drive / "outputs"
    ver = item.version or latest_version(out)
    res: dict = {"version": ver, "folder": None, "blank": None, "preview": None, "slides": [], "files": [],
                 "missing": None}
    if ver is None:
        res["missing"] = f"no outputs/vN folder under {item.drive}"
        return res
    vdir = out / ver
    rel = lambda p: str(p.relative_to(content.parent))  # noqa: E731  "content/<...>"
    res["folder"] = rel(vdir)
    names = sorted(p.name for p in vdir.iterdir() if p.is_file()) if vdir.is_dir() else []
    if item.files:
        res["files"] = [rel(vdir / n) for n in item.files if n in names]
        if gone := [n for n in item.files if n not in names]:
            res["missing"] = f"not on Drive: {', '.join(gone)}"
    vids = [n for n in names if n.endswith(".mp4")]
    blank = [n for n in vids if re.search(r"blank|clean", n)] or [n for n in vids if "preview" not in n
                                                                  and not re.search(r"sbs|chipmunk", n)]
    prev = [n for n in vids if "preview" in n and "chipmunk" not in n]
    fix = out / f"{ver}-preview-fix"
    if fix.is_dir() and (fixed := sorted(p.name for p in fix.iterdir() if "preview" in p.name)):
        res["preview"] = rel(fix / fixed[0])
    elif prev:
        res["preview"] = rel(vdir / prev[0])
    if blank:
        res["blank"] = rel(vdir / blank[0])
    res["slides"] = [rel(vdir / n) for n in sorted(names, key=_natural) if re.match(r"deck-\d+\.png$", n)]
    if item.format == "reel" and not (res["blank"] or res["preview"]) and not res["missing"]:
        res["missing"] = f"no mp4 in {res['folder']}"
    if item.format == "carousel" and not res["slides"] and not res["missing"]:
        res["missing"] = f"no deck-N.png in {res['folder']}"
    return res


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


# ---- caption ------------------------------------------------------------------------------------------------------

_CAPTION_LINE = re.compile(r"^.*\bCaption\b[^`\n]*(`[^`\n]+`(?:\s*/\s*`[^`\n]+`)*)", re.M)


def caption_from_status(text: str) -> str | None:
    """The first `Caption ... \\`text\\`` line of a STATUS.md (newest section first by convention); a caption split over
    lines as `a` / `b` is joined with a space."""
    m = _CAPTION_LINE.search(text)
    return " ".join(re.findall(r"`([^`]+)`", m[1])) if m else None


def caption_for(item: Item, projects: Path) -> tuple[str, str]:
    """(caption, source). Catalog first, then the project's STATUS.md, else a placeholder that says it is one."""
    if item.caption:
        return item.caption, item.caption_source or "catalog"
    if item.project and (st := projects / item.project / "STATUS.md").is_file():
        if c := caption_from_status(st.read_text()):
            return c, f"STATUS.md of data/projects/{item.project}"
    return item.title.lower(), "placeholder (no caption found): write one before posting"


# ---- slots --------------------------------------------------------------------------------------------------------

def first_slot_day(now: datetime) -> date:
    """Today if 10 AM Eastern is still at least an hour away, else tomorrow."""
    local = now.astimezone(ET)
    return local.date() if local.time() < time(SLOT_TIME.hour - 1, SLOT_TIME.minute) else local.date() + timedelta(1)


def order(items: list[Item]) -> list[Item]:
    """Most time-sensitive first (earliest stale-after date), then rank, then id."""
    return sorted(items, key=lambda i: (i.stale_after or date.max, i.rank, i.id))


def slot_for(day: date) -> dict:
    t = datetime.combine(day, SLOT_TIME, ET)
    return {"local": t.strftime("%Y-%m-%d %H:%M ET"), "iso": t.isoformat(),
            "utc": t.astimezone(timezone.utc).strftime("%H:%M UTC")}


def why_slot(item: Item, n: int, day: date) -> str:
    head = (f"time-sensitive, goes stale after {item.stale_after.isoformat()}" if item.stale_after
            else f"#{n} in the queue")
    tail = item.why or "evergreen; one post a day"
    return f"{head}: {tail}; 10 AM ET per the owner's posting note"


# ---- predictions --------------------------------------------------------------------------------------------------

def predict(bucket: str) -> dict:
    """Views point = median of the bucket's rows, range = their min..max (a single row gets x0.5..x2, said so).
    Follows per 1K = pooled follows / pooled views over the rows that recorded follows when there are 2 or more (a
    median of mostly-zero rows would claim 0), else the meme baseline 0.14, named as borrowed."""
    b = BASIS[bucket]
    views = [v for _, v, _ in b["rows"] if v is not None]
    withf = [(v, f) for _, v, f in b["rows"] if f is not None and v]
    n = b.get("n", len(b["rows"]))
    lo, hi, pt = min(views), max(views), int(statistics.median(views))
    spread = ""
    if lo == hi:
        lo, hi, spread = pt // 2, pt * 2, "; range is x0.5-x2 around one number (guess)"
    if len(withf) >= 2:
        fr = [f / v * 1000 for v, f in withf]
        f_pt = round(sum(f for _, f in withf) / sum(v for v, _ in withf) * 1000, 2)
        f_lo, f_hi, f_note = round(min(fr), 2), round(max(fr), 2), f"follows/1K pooled over {len(withf)} rows"
    else:
        f_pt, f_lo, f_hi = MEME_FOLLOWS_PER_1K, 0.0, round(MEME_FOLLOWS_PER_1K * 3, 2)
        f_note = f"follows/1K borrowed from the meme baseline 0.14 ({len(withf)} rows of this bucket recorded follows)"
    thin = f"n={n}, under 5: a written guess to score, not a forecast" if n < 5 else f"n={n}"
    return {"bucket": bucket, "views_point": pt, "views_low": lo, "views_high": hi, "follows_per_1k_point": f_pt,
            "follows_per_1k_low": f_lo, "follows_per_1k_high": f_hi,
            "basis": "; ".join(lbl for lbl, _, _ in b["rows"]), "basis_n": n, "note": f"{thin}{spread}; {f_note}; {b['note']}"}


def read_predictions(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_predictions(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, PRED_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in PRED_COLUMNS})
    tmp.replace(path)


def record_prediction(path: Path, item: Item, slot_iso: str, now: datetime, repredict: bool = False) -> dict:
    """The item's prediction row. Written once: the prediction is made before posting, so a later pack reuses it
    (repredict=True appends a new one)."""
    rows = read_predictions(path)
    mine = [r for r in rows if r["item"] == item.id]
    if mine and not repredict:
        return mine[-1]
    row = {"item": item.id, "predicted_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
           "slot": slot_iso, "format": item.format, **predict(item.bucket)}
    write_predictions(path, rows + [row])
    return {k: "" if row.get(k) is None else str(row.get(k)) for k in PRED_COLUMNS}


def score(path: Path, item_id: str, snap, now: datetime | None = None) -> dict:
    """Fill the actuals of the item's newest prediction from a postgame Snapshot. Unknown follows stay empty."""
    rows = read_predictions(path)
    idx = [i for i, r in enumerate(rows) if r["item"] == item_id]
    if not idx:
        raise ValueError(f"no prediction for {item_id!r} in {path}")
    r = rows[idx[-1]]
    views = snap.summary.views
    follows = snap.actions.follows if snap.actions.follows is not None else snap.summary.follows
    lo, hi, pt = float(r["views_low"]), float(r["views_high"]), float(r["views_point"])
    r.update({"snapshot": f"{snap.slug} {snap.taken} (day {snap.day})",
              "scored_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
              "actual_views": views, "actual_follows": follows,
              "actual_follows_per_1k": None if follows is None or not views else round(follows / views * 1000, 3),
              "views_in_range": lo <= views <= hi, "views_error_pct": round((views - pt) / pt * 100, 1) if pt else None})
    write_predictions(path, rows)
    return r


# ---- the pack -----------------------------------------------------------------------------------------------------

_FINAL = re.compile(r"\bfinal\b|ready to post", re.I)


def unlisted_projects(projects: Path, named: set[str], since: str = "") -> list[str]:
    """Project folders whose STATUS.md head says final/ready but that the catalog doesn't name: a person checks them."""
    out = []
    for st in sorted(projects.glob("*/STATUS.md")):
        name = st.parent.name
        if name in named or name < since:
            continue
        head = "\n".join(st.read_text(errors="replace").splitlines()[:8])
        if _FINAL.search(head) and not re.search(r"\bnot a post\b", head, re.I):
            out.append(name)
    return out


def build(cat: Catalog, *, content: Path, projects: Path, predictions: Path, now: datetime,
          repredict: bool = False, unlisted_since: str = "") -> dict:
    """The pack as a dict (index.json). Writes prediction rows for slotted items that don't have one."""
    ready = order([i for i in cat.items if i.status == "ready"])
    day0 = first_slot_day(now)
    items, n = [], 0
    for it in ready:
        files = resolve_files(content, it)
        if files["missing"] and not (files["blank"] or files["preview"] or files["slides"] or files["files"]):
            items.append({"id": it.id, "title": it.title, "skipped": files["missing"]})
            continue
        day = day0 + timedelta(n)
        n += 1
        cap, src = caption_for(it, projects)
        slot = slot_for(day)
        pred = record_prediction(predictions, it, slot["iso"], now, repredict)
        items.append({"id": it.id, "title": it.title, "format": it.format, "slot": slot,
                      "why_this_slot": why_slot(it, n, day), "files": files, "caption": cap, "caption_source": src,
                      "hashtags": HASHTAGS, "prediction": {k: pred[k] for k in PRED_COLUMNS[2:14]}, "note": it.note})
    others = [{"id": i.id, "title": i.title, "status": i.status, "posted": i.posted, "note": i.note}
              for i in cat.items if i.status != "ready"]
    named = {i.project for i in cat.items if i.project}
    return {"date": now.astimezone(ET).date().isoformat(), "generated_at": now.astimezone(timezone.utc).isoformat(
        timespec="seconds"), "rule": "nothing here is ever posted by an agent: Muk posts by hand",
            "items": items, "not_slotted": others, "unlisted": unlisted_projects(projects, named, unlisted_since)}


def _n(v) -> str:
    try:
        return f"{float(v):,.0f}"
    except (TypeError, ValueError):
        return "?"


def readme(pack: dict) -> str:
    L = [f"# Ready to post, {pack['date']}", "",
         "Nothing here is posted by an agent. Muk posts by hand; one item a day at about 10 AM Eastern.",
         "Predictions are written guesses with their basis and n (most buckets are n < 5); they are scored later by "
         "`wonhee ready score <id> <postgame snapshot>`.", ""]
    slotted = [i for i in pack["items"] if "slot" in i]
    for i in slotted:
        p, f = i["prediction"], i["files"]
        L += [f"## {i['slot']['local']}: {i['title']} (`{i['id']}`, {i['format']})", "",
              f"- why this slot: {i['why_this_slot']}"]
        if f["blank"]:
            L.append(f"- post this (blank): `{f['blank']}`")
        if f["preview"]:
            L.append(f"- preview (caption burned in, review only): `{f['preview']}`")
        if f["slides"]:
            L.append(f"- slides in order: " + ", ".join(f"`{s}`" for s in f["slides"]))
        if f["files"]:
            L.append(f"- files: " + ", ".join(f"`{s}`" for s in f["files"]))
        L += [f"- caption: `{i['caption']}` ({i['caption_source']})",
              f"- hashtags: {' '.join(i['hashtags'])}",
              f"- prediction: {_n(p['views_point'])} views (range {_n(p['views_low'])}-{_n(p['views_high'])}), "
              f"{p['follows_per_1k_point']} follows/1K (range {p['follows_per_1k_low']}-{p['follows_per_1k_high']}); "
              f"basis n={p['basis_n']}: {p['basis']}", f"  - {p['note']}"]
        if i.get("note"):
            L.append(f"- note: {i['note']}")
        L.append("")
    if skipped := [i for i in pack["items"] if "skipped" in i]:
        L += ["## Skipped (files missing)", ""] + [f"- `{i['id']}`: {i['skipped']}" for i in skipped] + [""]
    if pack["not_slotted"]:
        L += ["## Not slotted", ""]
        L += [f"- `{o['id']}` {o['title']}: {o['status'].replace('_', ' ')}"
              + (f" {o['posted']}" if o["posted"] else "") + (f". {o['note']}" if o["note"] else "")
              for o in pack["not_slotted"]] + [""]
    if pack["unlisted"]:
        L += ["## Found, not in the catalog (check whether they are ready)", ""]
        L += [f"- `data/projects/{u}`" for u in pack["unlisted"]] + [""]
    return "\n".join(L)


def write_pack(pack: dict, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(pack, indent=1, default=str) + "\n")
    (out / "README.md").write_text(readme(pack) + "\n")
    return out
