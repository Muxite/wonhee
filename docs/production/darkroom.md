# Darkroom: raw photos into primes, by hand or by agent

How to use the darkroom. The contract, the numbers and what is not done yet: [darkroom design](../specs/2026-12-26-darkroom-design.md).
Everything in this doc works on the same edit files: Muk moving a slider on the page and an agent calling `darkroom set`
can both work on one edit, in any order.

## What a photo turns into

```
<shoot>/edits/DSC04693.ARW--main.json          the sliders, crops, source hash, and what has been exported
<shoot>/edits/log/DSC04693.ARW--main.jsonl     every saved version, for undo
<shoot>/primes/DSC04693--main.jpg | .tif       full size, sRGB (the edit's full frame)
<shoot>/crops/DSC04693--main--4x5.jpg          a named crop of that edit
```

A **prime** is the full uncropped frame, developed at full size: good enough to cut any format from later. One
original can have several **edits** (`main`, `moody`, whatever name), and each edit can have several named **crops**.
With no raw beside it, a JPEG is the original. Nothing here looks for a subject: a frame that is all sky, a wall, or
an empty street is as finished a photo as one with a person in it, and a crop is placed where you (or an agent) put
it, never aimed at a guess.

## Muk, by hand

```bash
uv run wonhee darkroom serve ~/drive/content/photo-taste/pairs
```

Open the printed `http://127.0.0.1:8791/` (or the tailnet address if you serve with `--host`) in a browser — on
your laptop, tablet or phone. Pick a photo from the strip. Drag a slider: something moves within about 100 ms, the
sharp picture lands within half a second of letting go. `\` holds the before picture, `1` zooms to real pixels,
`Z` undoes. **Starting points** give you a whole edit to begin from, at any strength; **masks** limit a change to
one area (sky, a named thing, a brush stroke, a gradient); **crops** are placed, not aimed. **Check** (bottom of the
side panel) tells you if an edit has gone further than your own edits usually do, or has done visible damage
(blown highlights, crushed blacks, a flattened colour, a halo, added noise, smoothed-away detail) — read a colour
cast as a note, since that can be the point of an edit. **Export prime** / **Export crops** write the files above.

**When to stop:** the page tells you, it doesn't decide for you. `check` never says whether a photo looks good —
only whether something measurable broke. A note (the text box under "Note and versions") is for *why*, so a later
look (yours or an agent's) knows what you were going for.

## An agent, by command

```bash
uv run wonhee darkroom open DSC04693.ARW                               # size, meta, sliders, edit names, history
uv run wonhee darkroom new DSC04693.ARW --name moody                    # another edit of the same photo
uv run wonhee darkroom set DSC04693.ARW --set exposure=0.3 --set contrast=+=8
uv run wonhee darkroom preview DSC04693.ARW --out /tmp/look.jpg --long 1200
uv run wonhee darkroom check DSC04693.ARW                               # damage against the unedited frame
uv run wonhee darkroom prime DSC04693.ARW                               # full frame, full size, into primes/
uv run wonhee darkroom crop DSC04693.ARW --ratio 4x5 --at 0.5,0.3       # a crop, saved and exported
uv run wonhee darkroom origin --path primes/DSC04693--main.jpg          # where a file came from
uv run wonhee darkroom undo DSC04693.ARW                                # back a version
```

Same functions as `service.darkroom`, same tool as MCP `darkroom`. `action` is one of `open`, `edits`, `new`, `set`,
`preview`, `check`, `prime`, `crop`, `origin`, `undo` (plus `serve` and `setup`, which are page/setup-only). `--folder`
scopes which other edits of the shoot a moved original can be found under; default is the photo's own shoot folder
(`book.shoot_of`: a `gem`/`top`/`raw`/`pruned` pick folder resolves to its parent).

`set`'s `--set KEY=VALUE` (repeatable) takes the same keys the page's sliders write: a slider name (`exposure`,
`clarity`, `dehaze`, ...), a mask slider (`mask.sky.exposure`), the colour mixer (`mixer.orange.sat`), colour
grading (`grade.shadows.hue`), a curve (`curve`, `"0,0;0.3,0.2;1,1"`), or `mono` / `filter` / `lens`. `+=5` / `-=5`
moves from wherever the slider is now. **A slider Muk moved by hand is locked**: an agent's `set` on it is refused
unless `--force` (`by=person` on the set that locked it is what did the locking, not the key itself — an agent
that sets with `--by person` on Muk's behalf should only do that when actually relaying his decision).

**When an agent should stop and ask Muk:** `check` crosses a limit it cannot pull back without undoing the point of
the edit; the photo has no raw and `has_raw` names a sibling raw that should be used instead; two edits plausibly
both want the name `main` (ambiguous intent, not a file conflict — the file conflict itself is handled: `set`
reads fresh each call, so two agents setting in sequence never lose an update, they just don't coordinate on intent).

## When `check` is wrong

`check`'s `plastic` (detail-smoothed-away) measure can read a frame with **no edit at all** as damaged, when the
unedited frame already has less fine detail than the measure's own floor — a smooth sky, a flat wall, the kind of
subjectless photo Muk explicitly wants supported. This is not fixed (the design says to leave `check.py`'s fitted
numbers alone); see the design doc's Drift entry. If `check` flags a `plastic` reading on a photo you didn't touch,
or that looks unaffected to you, that is this case — don't pull back a slider chasing it.

## Setup

```bash
uv run wonhee darkroom setup   # downloads darktable 5.8.0 (GPL-3, ~300 MB), hash-checked, run as its own process
```

darktable develops camera raws (demosaic, highlight rebuild, lens correction, profiled noise); nothing from it is
linked into wonhee. OneFormer (MIT, weights downloaded on first mask use) names mask targets (sky, tram, building,
road, person, ...). See [THIRD_PARTY.md](../THIRD_PARTY.md).

## Measured

- **Peak memory, one raw at a time, darktable child included:** about 2.5 GB total (our process + darktable), on a
  24 MP ARW, measured with `scripts/darkroom_bench.py` (reads `/proc/<pid>/status` for the whole process tree, plus
  the kernel's own cgroup `memory.peak` as a cross-check) inside `capped 4 --`. darktable's own share is about 2.1 GB
  of that: previously unmeasured (the spec's earlier 2.5 GB figure was wonhee's own process only).
- **Guide caching** (added this round): a slider move that doesn't feed the shared regional-tone/clarity/texture/haze
  guides (contrast, saturation, sharpen, whites, curves, masks' own sliders when the mask shape hasn't changed) now
  reuses the last 3 guide sets instead of rebuilding them. Verified pixel-identical against an uncached render on 11
  slider families plus a mask change (`tests/test_darkroom_engine.py`). On a warm 24 MP session at 900 px: a slider
  that skips the guides renders in ~90-110 ms; one that rebuilds them, ~130-155 ms.
- **Render speed** (same raw, `scripts/darkroom_bench.py`): at the page's drag resolution (long side 900), the first
  render after a reset is slower (guides and the resize pyramid both cold); once warm, a slider move renders in well
  under 300 ms at every preview size up to 1400 px long side; a full-size prime takes 5.6-6.7 s (JPEG).
- **Drag speed (AUT-533)**: while a slider moves the page asks for a 512 px copy (`?drag=768` in the address tries 768)
  whose guides are made at that size; letting go asks for the sharp picture at screen size. After opening a photo and
  after "Clear edit" the page asks the server to `warm` (guides and small copies at 512, 768, 1024, 700, 300 and the screen
  size, one step at a time; clarity, texture, haze and glow maps included, so no slider meets a cold guide). Background work
  (warm-up, starting-point thumbnails, check) takes the render lock only when no slider render waits, and gives it back
  between its own renders. Pages number their requests and the server drops a render a newer one has replaced; two
  renders are in flight at once while dragging.
  `scripts/darkroom_page_bench.py speed` (5 photos: 4 raws and one PNG, 14 slider families, each from a cold session,
  drag made inside the page, phone = Pixel 7 profile with the CPU 4x slower), box at load average 6-8 from other jobs:

  | per `input` event, time to the next painted picture | before median / p95 | after median / p95 |
  |---|---|---|
  | desktop 1280x800 | 439 / 1035 ms | 30 / 126 ms |
  | phone, CPU 4x slower | 475 / 1845 ms | 33 / 147 ms |

  First move of each drag: p95 1132 -> 208 ms (desktop), 2005 -> 248 ms (phone). Sharp picture after letting go: p95
  3503 -> 212 ms (desktop), 1566 -> 236 ms (phone). **The 100 ms p95 target is not met** (about 130-160 ms, the first
  move of a drag is the slowest, and two of the five photos are worse than the rest); the 500 ms sharp target is.
  Repeat runs on the same code moved p95 by +-30 ms with the box's load. Not done: zoomed 1:1 dragging still renders the
  window at full size.
- **Drag copy against the sharp picture** (`scripts/darkroom_proxy_diff.py`, 12 taste photos, natural edit and a heavy edit
  with clarity, texture, dehaze, glow, grain, vignette and sharpening, copy compared with the sharp 1400 px picture shrunk
  to its size, delta E 76, about 2.3 is the least visible): mean of means 0.54 (512) / 0.57 (768) / 0.62 (the old 900 px copy)
  for natural, 0.70 / 1.10 / 0.73 for heavy; worst photo mean 1.67 (DSC04693, heavy, 768), worst 99th percentile 15 (at
  edges, from the resampling alone: an unedited frame already reads 1.0 mean, 5-6 p99). Clarity, texture and haze radii are
  fractions of the picture's long side, so they already scale; each adds under 0.1 to the difference. Grain at 768 adds 0.6
  (its random pattern cannot match once shrunk). Sharpening below a quarter pixel is skipped on both, as before.
- **Peak memory with the warm-up**: unchanged, 2540 MB (darktable's 2097 MB at open is the peak; the warm-up adds under
  50 MB and takes about 0.6 s).
- **Layout, all four required sizes** (`scripts/darkroom_page_bench.py shots`, a made-up photo, no raw needed): no
  horizontal overflow; the photo keeps at least 52% of the screen while a slider is being moved, at every phone/tablet
  size (360x740, 390x844, 820x1180); touch targets are at least 44x44 px. **Fixed this round**: at a phone width, the
  page's `#view` is `position: sticky`, but `html,body{height:100%}` (set for every width) made its sticky containing
  block bounded by the viewport height rather than the much taller scrolled page, so a few hundred pixels into a
  scroll it detached and the photo could scroll fully off screen — this was the "top bar fails on a phone" case named
  in the design doc. Fixed by letting body/document height flow naturally below 860px; screenshots before/after in
  the PR. Also bumped a few 42px-wide buttons (crop ratios, curve channel) to the 44px minimum.
