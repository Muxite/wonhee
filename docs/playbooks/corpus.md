# Corpus: the standing niche record

`wonhee corpus` keeps a fresh, niche-wide record of other people's posts and reads each one into one fixed schema,
so format claims come with a median and an n instead of vibes. It copies the shape of the JEV demo (1,755 UGC videos,
11 formats, a deal median of 839 plays, an AI cost ticker) and none of its formats.

## Why this shape

Every step is bulk structured extraction, not judgment. The local intern fails at free-form analysis and does well
at filling enums from a catalog, and it runs for free all day. The corpus is always fresh, so the content card's
`fresh_evidence` (examples in the last 14 days, alive / cooling / dead) is filled from data instead of memory.

## Pipeline

| Step | Command | Lane | Notes |
|---|---|---|---|
| Pull | `corpus pull [--niche N] [--force]` | timer, every 2 h (pulls only when `every_hours` has passed since the last pull that returned; resnaps and cap skips don't reset it; a failed pull waits 24 h) | Apify `instagram-reel-scraper` per 5 accounts, `instagram-hashtag-scraper` per tag. Budget: `WONHEE_CORPUS_APIFY_CAP` (4.50) per Apify cycle (15th to 14th). First pull 2026-12-16: 377 posts for US$0.96 |
| Feed posts | `posts_per_account: N` in niches.yaml | with the pull | the reel scraper skips carousels and photos, so these come from `instagram-scraper` (profile URLs, `resultsType: posts`). They have no public play count: ranked on **likes** in their own table, never mixed with reel plays (2026-12-17) |
| Prep | `corpus work --lane prep [--forever]` | CPU, `wonhee-corpus-prep.service` (3 GB cap, nice 10) | download, 1 fps tesseract OCR (dedup consecutive), faster-whisper `small` int8 on CPU (`WONHEE_CORPUS_WHISPER`), one contact sheet kept, video deleted. ~38 s a reel |
| Extract | `corpus work --lane extract [--forever]` | intern, `wonhee-corpus-extract.service` | one call per post, ~20 s, one retry on validation. Stands aside 03:20-06:45 Toronto (intern exam + kaizen; `WONHEE_CORPUS_QUIET`) |
| Rank | `corpus rank [--export DIR]` | timer | promote `new:` formats used 3+ times, `priors.json`, top-decile cards, pages |
| Page | `corpus page [--niche N]` | | `data/corpus/corpus-<niche>.html` |
| Counter | `corpus status` | | agent-hours (sum of work wall time), queue depth, posts, tokens, US$ |
| Prior | `corpus prior FORMAT [--niche N]` | | the base rate and `fresh_evidence` block for a content card |

When a lane's queue is empty it finds filler (prepped posts never extracted, then low-confidence and old-schema
anatomies) before it sleeps.

## Rules the code enforces

- Median, never mean. n beside every number. n < 5 is listed and never ranked.
- Posts younger than 3 days are dots on the page (small, faded) but not in any median: their views still grow.
- `outlier` = plays / the creator's own median (needs 3+ posts from that creator), so a format doesn't win just
  because big accounts use it.
- Plays and likes never go into the extraction prompt.
- Extraction is from OCR + transcript only (the intern has no eyes). A purely visual post gets low confidence.

## Caveats (say them when quoting the corpus)

- UGC ads and creator-economy funnels are not our niche, and a format that wins on views can fail our credibility
  gates (`docs/audience/README.md`). Steal the pipeline, not the formats.
- Hashtag pulls are whatever Apify's scraper returns for the tag, not a random sample.
- Bio claims such as revenue numbers are funnel copy, not audited data.
- Public play counts are Instagram's numbers at snapshot time.

## Files

`data/corpus/`: `corpus.db` (post, snapshot, prep, anatomy, format, work, spend), `niches.yaml`, `posts/<code>/`
(sheet + slides), `cards/`, `priors.json`, `counter.json`, `corpus-*.html`.
