---
name: postgame-insights
description: Turn the owner's Instagram "Reel insights" screenshots (overview, engagement, audience) into the numbers section of a post-game analysis. Use when the owner pastes insights screenshots and asks for a PGA or post-mortem of a post.
---

# Post-game numbers from insights screenshots

The owner sends the same screenshots every time, in roughly the same order. Reading them is the only step that needs a
vision model. Validation, rates, deltas against the last snapshot, the PGA section and the registry row are code
(`wonhee/postgame.py`). **Writing why the post worked is not part of this skill**: it needs the post's content and
judgement. Say so and leave PGA §3 for a person or a stronger model, or add only data-grounded bullets.

## Two ways in (pick one; both end in the same PGA section)

**A. wonhee reads the screenshots** (default; needs no vision ability from you, so a script, a cheap model or any agent can do it):

```bash
uv run wonhee postgame ingest <slug> shot1.jpg shot2.jpg ... --posted YYYY-MM-DD [--taken "YYYY-MM-DD HH:MM"] [--clip-seconds 19.9] [--dry-run]
```

MCP: `postgame_ingest(slug, posted, images=[paths], taken, clip_seconds, dry_run, force)`. One vision call (about half a
cent, on the cost ledger as the node `postgame_read`, cached by screenshot content so re-running is free). Pass every
screenshot in any order. The model's reading is always kept in `data/postgame/inbox/<slug>-<date>.json`.

**B. You read them** (when you can see images): fill the JSON yourself, then `uv run wonhee postgame add file.json`
(MCP `postgame_add`). Shape: `uv run wonhee postgame schema`. Field map:

| Tab and section | Fields |
|---|---|
| Overview > Summary | `summary.views`, `viewers`, `avg_watch_s`, `follows`. "Crossposted to Facebook" also gives `views_instagram`, `views_facebook` |
| Overview > Views over time | `typical_views`: the dashed "your typical reel" plateau (approximate), if shown |
| Overview > What impacts your views | `rates`: skip, share, like, save, repost, comment, each `{pct, label}`; label is the word under it: `higher`, `lower` or `typical` |
| Overview > How long people watched | `retention`: `[second, % still watching]` points; `clip_seconds` from the x axis end |
| Overview > Top sources of views | `sources` |
| Engagement > Actions after viewing | `actions.profile_visits`, `bio_link_taps`, `follows` (a row not shown is null) |
| Engagement > Interactions | `interactions` (exact totals); also `header_counts` from under the thumbnail, used to cross-check |
| Engagement > When people liked | `likes_curve`: `[second, % of likes]` points |
| Audience | `audience.followers_pct`, `non_followers_pct`, and the Age, Country, Gender tabs (a screenshot each) |

Unreadable is `null`, **never guessed and never 0**. Curves are approximate: 6 to 12 points.

## Steps

1. The slug is the PGA file stem in `docs/postgame/` (`YYYY-MM-DD-<name>`). No PGA yet: copy `docs/postgame/TEMPLATE.md`
   to it and fill section 1 from the owner's words. `posted` is the post date. The phone clock has no date: use today.
2. Dry run first (`--dry-run`): compare two or three numbers with the screenshots. A wrong number copied into a PGA lives on.
3. Run for real. The tool inserts or replaces that day's section at the top of "## 2. Result", keeps the snapshot in
   `data/postgame/<slug>/`, computes deltas against the previous one, and updates the registry row.
4. **It refuses to write when the numbers contradict each other** (viewers above views, shares differing between the
   Engagement tab and the thumbnail, percentages over 100, and so on). Fix the kept JSON and run `postgame add` on it, or
   pass `--force` only if the screenshots really show it.
5. Optionally add a few **data-only** bullets under PGA §3 (what changed since the last snapshot, how the audience differs
   from the previous post). Mark guesses as guesses. Tick the follow-up as done.

## Calling it from another system

Anything that can run a command or speak MCP can use it: the CLI above, the MCP tools `postgame_ingest`, `postgame_add`
and `postgame_schema`, or `wonhee.service.postgame_ingest(conn, settings, images, slug, posted, ...)` from Python.
Images are paths on this machine. It does not depend on moeka or any particular agent; a bridge such as moeka can call
the same MCP tool when it is ready. What it deliberately does not do is write PGA §3 (why it worked): that needs the
post's content and judgement.

## Do not

- Commit `docs/postgame/20*.md` or `data/postgame/`: private, gitignored.
- Overwrite an earlier snapshot of another date. A same-date run replaces that day only.
