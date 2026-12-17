"""postgame: turn one owner-reported Instagram insights snapshot into the Result section of a PGA.

Why it exists: every post gets a post-game analysis (docs/postgame/README.md) and the numbers part is mechanical. The
owner sends the same 9 Instagram "Reel insights" screenshots each time (overview, engagement, audience). Reading them
into a fixed JSON is the only step that needs a vision model; this module does the rest as plain code: validate, keep the
snapshot, compute rates and deltas, write the PGA section, update the registry row. It deliberately does not write the
"why it worked" part (PGA §3), which is judgement and is left to a person or a stronger model.

Engine only: files in, text out, no DB. Unknown numbers are None and print as "not recorded", never 0."""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
PGA_DIR = REPO_ROOT / "docs" / "postgame"
SNAP_DIR = REPO_ROOT / "data" / "postgame"
SCHEMA_VERSION = 1


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Summary(_M):
    views: int
    viewers: int | None = None
    views_instagram: int | None = None      # shown only when the reel is crossposted to Facebook
    views_facebook: int | None = None
    avg_watch_s: float | None = None
    follows: int | None = None


class Interactions(_M):
    likes: int | None = None
    comments: int | None = None
    reposts: int | None = None
    shares: int | None = None
    saves: int | None = None


class Actions(_M):
    profile_visits: int | None = None
    bio_link_taps: int | None = None
    follows: int | None = None


class Rate(_M):
    """One Instagram "What impacts your views" row: the percentage and the word under it (higher, lower or typical)."""
    pct: float
    label: str | None = Field(None, pattern="^(higher|lower|typical)$")


class Audience(_M):
    followers_pct: float | None = None
    non_followers_pct: float | None = None
    countries: dict[str, float] = {}        # as listed on screen (top 5)
    age: dict[str, float] = {}              # "13-17" .. "65+"
    gender: dict[str, float] = {}           # "men", "women"


class Reading(_M):
    """Everything the screenshots show, and nothing else. This is the schema the vision model fills in."""
    clip_seconds: float | None = None       # the right-hand time label on the retention graph, in seconds
    header_counts: Interactions | None = None   # the five numbers under the thumbnail: only used to cross-check `interactions`
    summary: Summary
    interactions: Interactions = Interactions()
    actions: Actions = Actions()
    rates: dict[str, Rate] = {}             # skip, share, like, save, repost, comment
    sources: dict[str, float] = {}          # "Reels tab", "Feed", ...
    audience: Audience = Audience()
    retention: list[tuple[float, float]] = []     # (second, % still watching), read off the graph: approximate
    likes_curve: list[tuple[float, float]] = []   # (second, % of likes), read off the graph: approximate
    typical_views: int | None = None        # the "your typical reel" plateau, if read off the graph


class Snapshot(Reading):
    """A reading plus which post it is and when the screenshots were taken."""
    schema_version: int = SCHEMA_VERSION
    slug: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}-[a-z0-9-]+$")   # the PGA file stem
    posted: date
    taken: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}( \d{1,2}:\d{2})?$")   # screenshot date and phone clock
    notes: str = ""

    @property
    def taken_date(self) -> date:
        return date.fromisoformat(self.taken[:10])

    @property
    def day(self) -> int:
        return (self.taken_date - self.posted).days


def load(src: str | Path) -> Snapshot:
    """``src`` is a file path or the JSON text itself (a chat bridge sends text, a person points at a file)."""
    text = str(src)
    raw = text if text.lstrip().startswith("{") else Path(text).read_text()
    try:
        return Snapshot.model_validate_json(raw)
    except ValidationError as e:
        raise ValueError(f"invalid snapshot: {e}") from None


def history(slug: str, snap_dir: Path | None = None) -> list[Snapshot]:
    d = (snap_dir or SNAP_DIR) / slug
    return sorted((Snapshot.model_validate_json(p.read_text()) for p in d.glob("*.json")), key=lambda s: s.taken) if d.is_dir() else []


def save(snap: Snapshot, snap_dir: Path | None = None) -> Path:
    d = (snap_dir or SNAP_DIR) / snap.slug
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{snap.taken_date.isoformat()}.json"
    p.write_text(snap.model_dump_json(indent=1))
    return p


# ---- formatting: unknown is "not recorded", never 0 ------------------------------------------------------------------

def _n(v) -> str:
    return "not recorded" if v is None else f"{v:,}"


def _pct(part, whole, digits=2) -> str | None:
    return None if part is None or not whole else f"{100 * part / whole:.{digits}f}%"


def _delta(cur, prev) -> str:
    if cur is None or prev is None:
        return ""
    d = cur - prev
    pct = f" ({100 * d / prev:+.1f}%)" if prev else ""
    return f"{d:+,}{pct}"


def _kv(d: dict[str, float]) -> str:
    return ", ".join(f"{k} {v:g}%" for k, v in d.items()) or "not recorded"


def _curve(c: list[tuple[float, float]]) -> str:
    return ", ".join(f"{p:g}% at {t:g} s" for t, p in c)


def derived(s: Snapshot) -> dict[str, str | None]:
    """Every ratio the PGAs quote. A ratio with a missing input is None."""
    v, w, i, a = s.summary, s.summary.viewers, s.interactions, s.actions
    follows = a.follows if a.follows is not None else v.follows
    out = {
        "views_per_viewer": None if not w else f"{v.views / w:.2f}",
        "likes_per_view": _pct(i.likes, v.views), "shares_per_view": _pct(i.shares, v.views),
        "saves_per_view": _pct(i.saves, v.views), "comments_per_view": _pct(i.comments, v.views),
        "follows_per_viewer": _pct(follows, w, 4), "profile_visits_per_viewer": _pct(a.profile_visits, w, 2),
        "follows_per_profile_visit": _pct(follows, a.profile_visits, 2),
        "shares_per_comment": None if not i.shares or not i.comments else f"{i.shares / i.comments:.0f}",
        "watch_vs_clip": None if v.avg_watch_s is None or not s.clip_seconds else f"{v.avg_watch_s / s.clip_seconds:.2f}",
    }
    return out


# ---- the PGA section --------------------------------------------------------------------------------------------------

def render(s: Snapshot, prev: Snapshot | None = None) -> str:
    v, i, a, au, d = s.summary, s.interactions, s.actions, s.audience, derived(s)
    follows = a.follows if a.follows is not None else v.follows
    p = prev
    head = f"### Snapshot {s.taken_date.isoformat()}, about day {s.day} (phone clock {s.taken[11:] or 'not recorded'})"
    rows = [("views", _n(v.views), _delta(v.views, p.summary.views) if p else ""),
            ("viewers", _n(v.viewers), _delta(v.viewers, p.summary.viewers) if p else ""),
            ("likes", _n(i.likes), _delta(i.likes, p.interactions.likes) if p else ""),
            ("comments", _n(i.comments), _delta(i.comments, p.interactions.comments) if p else ""),
            ("reposts", _n(i.reposts), _delta(i.reposts, p.interactions.reposts) if p else ""),
            ("shares", _n(i.shares), _delta(i.shares, p.interactions.shares) if p else ""),
            ("saves", _n(i.saves), _delta(i.saves, p.interactions.saves) if p else ""),
            ("average watch time", "not recorded" if v.avg_watch_s is None else f"{v.avg_watch_s:g} s"
             + (f" (clip is {s.clip_seconds:g} s)" if s.clip_seconds else ""), ""),
            ("profile visits", _n(a.profile_visits), _delta(a.profile_visits, p.actions.profile_visits) if p else ""),
            ("follows", _n(follows), _delta(follows, (p.actions.follows if p.actions.follows is not None else p.summary.follows) if p else None)),
            ("bio link taps", _n(a.bio_link_taps), _delta(a.bio_link_taps, p.actions.bio_link_taps) if p else "")]
    if v.views_instagram is not None:
        rows.insert(1, ("  of which Instagram / Facebook", f"{_n(v.views_instagram)} / {_n(v.views_facebook)}", ""))
    out = [f"{head}\n<!-- postgame:{s.taken_date.isoformat()} -->\n",
           f"| | day {s.day} |" + (f" change since {p.taken_date.isoformat()} |" if p else ""),
           "|---|---|" + ("---|" if p else "")]
    out += [f"| {k} | {val} |" + (f" {dl} |" if p else "") for k, val, dl in rows]
    comp = [f"{k.replace('_', ' ')} {val}" for k, val in d.items() if val is not None]
    out.append(f"\nComputed: {'; '.join(comp) if comp else 'not enough numbers'}.")
    if s.rates:
        out.append("Instagram's own rates: " + ", ".join(
            f"{k} **{r.pct:.1f}%**" + (f" ({r.label})" if r.label else "") for k, r in s.rates.items())
            + ". Labels are Instagram's comparison to your other reels; for skip, lower is better.")
    if s.sources:
        out.append(f"\nSources of views: {_kv(s.sources)}.")
    if s.retention:
        out.append(f"\nRetention (read off the graph, approximate): {_curve(s.retention)}.")
    if s.likes_curve:
        peak = max(s.likes_curve, key=lambda x: x[1])
        out.append(f"When people liked it (graph, approximate): {_curve(s.likes_curve)}. Peak at {peak[0]:g} s.")
    if s.typical_views is not None:
        out.append(f"Your typical reel plateaus at about {s.typical_views:,} views; this one is "
                   f"{s.summary.views / s.typical_views:.1f}x that.")
    if au.followers_pct is not None or au.countries or au.age or au.gender:
        out += ["\n**Audience:**\n", "| | |", "|---|---|"]
        if au.followers_pct is not None:
            out.append(f"| followers / non-followers | {au.followers_pct:g}% / {au.non_followers_pct:g}% |"
                       if au.non_followers_pct is not None else f"| followers | {au.followers_pct:g}% |")
        for name, dd in (("country", au.countries), ("age", au.age), ("gender", au.gender)):
            if dd:
                out.append(f"| {name} | {_kv(dd)} |")
        if au.countries:
            out.append(f"\nThe listed countries add up to {sum(au.countries.values()):.1f}% (top five only).")
    if s.notes:
        out.append(f"\n{s.notes}")
    return "\n".join(out) + "\n"


def write_pga(pga: Path, section: str, snap: Snapshot) -> str:
    """Insert (or replace, same date) the section at the top of '## 2. Result'. Returns 'inserted' or 'replaced'."""
    text = pga.read_text()
    m = re.search(r"^## 2\. Result.*\n", text, re.M)
    if not m:
        raise ValueError(f"{pga}: no '## 2. Result' heading to put the numbers under")
    marker = f"<!-- postgame:{snap.taken_date.isoformat()} -->"
    old = re.search(rf"^### [^\n]*\n{re.escape(marker)}\n.*?(?=^### |^## |\Z)", text, re.M | re.S)
    if old:
        pga.write_text(text[:old.start()] + section + "\n" + text[old.end():])
        return "replaced"
    at = m.end()
    pga.write_text(text[:at] + "\n" + section + text[at:])
    return "inserted"


def update_registry(registry: Path, snap: Snapshot) -> bool:
    """Rewrite the plays/likes cell of the row that links this PGA. False when no row links it."""
    lines = registry.read_text().split("\n")
    for n, line in enumerate(lines):
        if f"({snap.slug}.md)" in line and line.startswith("|"):
            cells = line.split(" | ")
            if len(cells) < 6:
                return False
            v, i = snap.summary, snap.interactions
            fol = snap.actions.follows if snap.actions.follows is not None else v.follows
            cells[3] = (f"{v.views:,} views / {i.likes:,} likes" if i.likes is not None else f"{v.views:,} views") + \
                (f", {fol:,} follows" if fol is not None else "") + f" (insights, day {snap.day})"
            lines[n] = " | ".join(cells)
            registry.write_text("\n".join(lines))
            return True
    return False


def check(s: Reading) -> list[str]:
    """Hard inconsistencies only: things that cannot all be true, so one of them was misread. Partial lists are fine
    (the age tab is often cut off), so sums are only checked from above."""
    w: list[str] = []
    v, a = s.summary, s.audience
    if v.viewers is not None and v.viewers > v.views:
        w.append(f"viewers {v.viewers:,} is more than views {v.views:,}")
    if v.views_instagram is not None and v.views_facebook is not None and abs(v.views_instagram + v.views_facebook - v.views) > 1:
        w.append(f"views {v.views:,} is not Instagram {v.views_instagram:,} + Facebook {v.views_facebook:,}")
    if a.followers_pct is not None and a.non_followers_pct is not None and abs(a.followers_pct + a.non_followers_pct - 100) > 0.6:
        w.append(f"followers {a.followers_pct:g}% + non-followers {a.non_followers_pct:g}% is not 100%")
    for name, d in (("sources", s.sources), ("countries", a.countries), ("age", a.age), ("gender", a.gender)):
        if sum(d.values()) > 100.6:
            w.append(f"{name} add up to {sum(d.values()):.1f}%, more than 100%")
        if any(not 0 <= x <= 100 for x in d.values()):
            w.append(f"{name} has a value outside 0 to 100%")
    if a.gender and len(a.gender) == 2 and abs(sum(a.gender.values()) - 100) > 0.6:
        w.append(f"gender adds up to {sum(a.gender.values()):.1f}%, not 100%")
    for name, c in (("retention", s.retention), ("likes_curve", s.likes_curve)):
        if any(not 0 <= p <= 100 for _, p in c):
            w.append(f"{name} has a value outside 0 to 100%")
        if [t for t, _ in c] != sorted(t for t, _ in c):
            w.append(f"{name} seconds are not in order")
    if s.retention and s.retention[0][1] < 85:
        w.append(f"retention starts at {s.retention[0][1]:g}%, it should start near 100%")
    h = s.header_counts
    if h:
        for k in ("likes", "comments", "reposts", "shares", "saves"):
            x, y = getattr(s.interactions, k), getattr(h, k)
            if x is not None and y is not None and abs(x - y) > max(1, 0.01 * max(x, y)):
                w.append(f"{k}: {x:,} on the Engagement tab but {y:,} under the thumbnail")
    return w


def commit(snap: Snapshot, *, pga: Path | None = None, registry: Path | None = None, snap_dir: Path | None = None,
           pga_dir: Path | None = None, write: bool = True, force: bool = False) -> str:
    """Render, check and (unless write=False) write one snapshot into the PGA, the snapshot history and the registry."""
    pga_dir = pga_dir or PGA_DIR
    pga = pga or pga_dir / f"{snap.slug}.md"
    prev = next((h for h in reversed(history(snap.slug, snap_dir)) if h.taken < snap.taken), None)
    section = render(snap, prev)
    warnings = check(snap)
    wtxt = "".join(f"WARNING: {x}\n" for x in warnings)
    if not write:
        return wtxt + section
    if warnings and not force:
        return (wtxt + "Nothing written: a number was probably misread. Fix the JSON (or pass force) and run it again.\n\n" + section)
    if not pga.exists():
        raise FileNotFoundError(f"{pga} does not exist: start it from docs/postgame/TEMPLATE.md first")
    how = write_pga(pga, section, snap)
    saved = save(snap, snap_dir)
    reg = update_registry(registry or pga_dir / "REGISTRY.md", snap)
    from wonhee import trials
    trials.hook(_trial)(snap, snap_dir, pga)
    return (f"{wtxt}{how} the day-{snap.day} snapshot in {pga}\nsaved {saved}\n"
            f"registry row {'updated' if reg else 'not found (add a row that links ' + snap.slug + '.md)'}\n"
            f"previous snapshot: {prev.taken if prev else 'none'}\n"
            "Not written: PGA §3 (why it worked or did not). That needs the post's content and a person's judgement.")


def _trial(snap: Snapshot, snap_dir: Path | None, pga: Path) -> None:
    """The post as one trial of loop `wonhee-postgame`: plays over the median of every other post's latest snapshot.
    Decision `hold`: the judge reads it at a fixed age, a later snapshot is a new row."""
    from statistics import median

    from wonhee import trials
    d = snap_dir or SNAP_DIR
    others = [h[-1].summary.views for p in d.iterdir() if p.is_dir() and p.name != snap.slug
              for h in [history(p.name, d)] if h] if d.is_dir() else []
    base = median(others) if others else None
    # baseline 1.0 = the median post, so the ledger's delta is how far above or below it this one landed
    trials.log("wonhee-postgame", f"{snap.slug} day {snap.day}", "hold", metric="plays_vs_own_median",
               value=round(snap.summary.views / base, 3) if base else None, baseline=1.0 if base else None,
               n=len(others), evidence=pga,
               note=f"{snap.summary.views} views at day {snap.day}; median of other posts' latest plays {base}")


def add(snapshot_json: str | Path, *, pga: Path | None = None, registry: Path | None = None, snap_dir: Path | None = None,
        pga_dir: Path | None = None, write: bool = True, force: bool = False) -> str:
    """Validate a snapshot someone else already read, store it, render it and (unless write=False) write it into the PGA
    and registry. Returns a report. Warnings from `check` stop the write unless force."""
    return commit(load(snapshot_json), pga=pga, registry=registry, snap_dir=snap_dir, pga_dir=pga_dir, write=write, force=force)


READ_SYSTEM = """You read Instagram "Reel insights" screenshots of one reel and copy the numbers into JSON.
The screenshots come from the Overview, Engagement and Audience tabs, in any order, often cut off or overlapping.
Every one shows the same five numbers under the thumbnail (likes, comments, reposts, shares, saves): copy them into
header_counts as well, they are used to catch misreads.
Where things are:
- Overview > Summary: views, viewers, average watch time (seconds), follows. If it says "Crossposted to Facebook", the
  Views row also splits into Instagram and Facebook: views_instagram, views_facebook.
- Overview > Views over time: the dashed line is "your typical reel": typical_views is where it plateaus (a number read
  off the graph), null when no such graph is shown.
- Overview > What impacts your views: rates {skip, share, like, save, repost, comment}: pct plus the word under it
  (higher, lower or typical, lower case). Skip rate is shown first.
- Overview > How long people watched: the line graph of the share of viewers still watching. retention is a list of
  [second, percent] read off it: 6 to 10 points, the first near 100%. clip_seconds is the right-hand time label on its
  x axis, in seconds (0:19 is 19).
- Overview > Top sources of views: sources, e.g. "Reels tab", "Feed", "Explore", "Profile", "Stories", "Search".
- Engagement > Actions after viewing: profile_visits, bio_link_taps, follows. A row that is not shown is null.
- Engagement > Interactions: likes, comments, reposts, shares, saves, the exact numbers (not the abbreviated ones). If the
  list has an Instagram/Facebook split, use the total.
- Engagement > When people liked your reel: likes_curve, [second, percent of likes] points read off the graph, 8 to 14
  points, include the peak.
- Audience: followers_pct and non_followers_pct, then Age, Country and Gender (separate tab each): age keys "13-17",
  "18-24", "25-34", "35-44", "45-54", "55-64", "65+"; gender keys "men", "women"; countries as listed (top five).
Rules: copy digits exactly. A number you cannot read, or a section no screenshot shows, is null (or an empty list or
object): never guess and never 0. Graph points are approximate, so read them against the axis labels. Ignore the phone
status bar and everything else."""


def snapshot_from_reading(reading_json: str, *, slug: str, posted: str, taken: str | None = None,
                          clip_seconds: float | None = None) -> Snapshot:
    """Turn the vision node's output into a Snapshot. Raises ValueError when the model's JSON does not fit the schema."""
    try:
        reading = Reading.model_validate_json(reading_json)
        snap = Snapshot(**reading.model_dump(), slug=slug, posted=date.fromisoformat(posted),
                        taken=taken or date.today().isoformat())
    except (ValidationError, ValueError) as e:
        raise ValueError(f"invalid reading: {e}") from None
    if clip_seconds is not None:
        snap.clip_seconds = clip_seconds
    return snap


def keep_reading(snap: Snapshot, snap_dir: Path | None = None) -> Path:
    """Keep what the model read, before anything is written, so a wrong number can be fixed and re-added for free."""
    inbox = (snap_dir or SNAP_DIR) / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    p = inbox / f"{snap.slug}-{snap.taken_date.isoformat()}.json"
    p.write_text(snap.model_dump_json(indent=1))
    return p


TRAIT_PROMPT = """
Next, PGA section 3 (written by a person; this tool never fills it): fill the Traits block from docs/taste/TRAITS.md.
  - Which traits (by number) were present or absent, against the stack predicted in section 1?
  - Outcome vs taxonomy: watch (avg watch vs clip, skip), rewatch (views per viewer), comments, shares (per like).
  - No shares: closer (26) or contrast (12) missing. No comments: no comment engine (27-31). No rewatch: nothing unfinished.
  - Mark every guess as a guess; unknown numbers stay blank."""


SCHEMA_EXAMPLE = {
    "slug": "2026-11-10-last-day-claude-max", "posted": "2026-11-10", "taken": "2026-11-16 18:08", "clip_seconds": 10.0,
    "summary": {"views": 5939, "viewers": 3529, "views_instagram": 5205, "views_facebook": 734, "avg_watch_s": 6, "follows": 0},
    "interactions": {"likes": 208, "comments": 5, "reposts": 3, "shares": 58, "saves": 10},
    "actions": {"profile_visits": 65, "bio_link_taps": 2, "follows": 0},
    "rates": {"skip": {"pct": 48.6, "label": "higher"}, "share": {"pct": 1.6, "label": "higher"}},
    "sources": {"Reels tab": 63.7, "Feed": 24.4},
    "audience": {"followers_pct": 8.5, "non_followers_pct": 91.5, "countries": {"Canada": 30.1}, "age": {"18-24": 57.6},
                 "gender": {"men": 90.4, "women": 9.6}},
    "retention": [[0, 100], [4, 50], [10, 8]], "likes_curve": [[0, 8], [2.5, 27], [10, 3]], "typical_views": 3000,
}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m wonhee.postgame")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="validate a snapshot, write it into the PGA and registry")
    a.add_argument("snapshot"); a.add_argument("--pga"); a.add_argument("--dry-run", action="store_true")
    a.add_argument("--force", action="store_true")
    sub.add_parser("schema", help="print an example snapshot")
    ns = ap.parse_args(argv)
    if ns.cmd == "schema":
        print(json.dumps(SCHEMA_EXAMPLE, indent=1))
        return 0
    print(add(ns.snapshot, pga=Path(ns.pga) if ns.pga else None, write=not ns.dry_run, force=ns.force))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
