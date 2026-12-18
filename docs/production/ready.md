# Ready pack: what to post today (`wonhee ready`)

Muk approved this on a decision card (2026-12-18): "Daily one-tap pack: agents prepare file, caption, hashtags and
slot in Drive each day; you post by hand." **Nothing is ever posted by an agent.** The pack only prepares files.
Design: [DESIGN.md](../DESIGN.md) Stage 6 "Ready pack".

## What it writes

`content/ready-to-post/<YYYY-MM-DD>/README.md` and `index.json` on Drive (through `scripts/drive_safe.py`, so it
never overwrites; a second run on the same day lands in `<date>/outputs/r-<HHMM>`), plus a local copy in
`data/audience/ready/<date>/`. For each finished, unposted item:

- the Drive paths of the newest `outputs/vN`: the blank to post, the preview to review (a `vN-preview-fix` folder
  replaces the preview), every `deck-N.png` of a carousel in order;
- the caption: the catalog's, else the first `Caption ... \`...\`` line of the project's STATUS.md, else a
  placeholder that says it is one;
- a fixed hashtag set (no hashtag rule exists in the docs; post #14 used 5);
- a slot: 10:00 America/New_York (the owner's posting note in the registry), one item a day, earliest stale-after
  date first, then rank; with a one-line "why this slot";
- a prediction (below).

Posted, reported-posted (unconfirmed) and held items are listed with the reason and never slotted. Project folders
from December whose STATUS.md head says "final" or "ready to post" but that the catalog does not name are listed as
"found, not in the catalog", for a person to check.

## The catalog

`data/audience/ready-catalog.json` (private, not in git): `{"items": [...]}`, one object per post:

| key | meaning |
|---|---|
| `id`, `title` | slug and a human name |
| `format`, `bucket` | `reel` / `carousel` / `photo`; the prediction bucket `meme_reel` / `carousel` / `photo` |
| `drive` | folder under Drive `content/` that holds `outputs/vN` |
| `version`, `files` | optional: pin a version folder; name the files (a photo pick) |
| `status`, `posted` | `ready`, `posted`, `reported_posted`, `held`; the day it went up |
| `caption`, `caption_source` | optional override (say who drafted it) |
| `project` | `data/projects/<name>` whose STATUS.md holds the caption |
| `stale_after`, `rank`, `why`, `note` | ordering and the words shown with the slot |

When Muk posts something: `wonhee ready posted <id> --date YYYY-MM-DD` (add `--unconfirmed` for a second-hand report),
and add the registry row (docs/postgame/REGISTRY.md) with its PGA due date.

## Predictions and scoring

Each slotted item gets one row in `data/audience/predictions.csv` the first time it appears (a later pack reuses it;
`--repredict` appends a new one). calibration.csv is one target signal per content card, so views and follows go in
this sibling file. The point is the median views of the bucket's registry rows and the range their min..max
(`wonhee/ready.py` `BASIS`, each row named with the day it was read); follows per 1K come from the rows that
recorded follows when there are two or more, else the meme baseline 0.14 is borrowed and the row says so. Every
row carries `basis_n`; under 5 it says "a written guess to score, not a forecast". Add a basis row when a PGA lands.

After the post's insights are in (`wonhee postgame ingest|add`):

```bash
uv run wonhee ready score <id> <postgame-slug>      # or a snapshot JSON file
```

fills actual views, follows, follows per 1K, whether views fell in the range, and the error in %.

## Running it

```bash
uv run wonhee ready              # build + push today's pack
uv run wonhee ready --no-push    # local copy only
```

Daily at 08:00 (machine local time, UTC on jifan, so 03:00 ET): `deploy/systemd/wonhee-ready.{service,timer}`.
Install: `cp deploy/systemd/wonhee-ready.{service,timer} ~/.config/systemd/user/ && systemctl --user daemon-reload &&
systemctl --user enable --now wonhee-ready.timer`.
