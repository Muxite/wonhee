# Darkroom: raw photos into primes, by hand or by agent

Status: approved (Muk, 2026-12-26: "Plan, test, experiment, execute"; a direct ask, so outside the feature freeze).

## What it is for

A **prime** is the full uncropped frame, developed from the raw at full size, good enough to cut any format from later.
With no raw, the JPEG is the original. One original can have several edits, each edit makes a prime, and each edit can
have many crops. No subject is assumed: a wide scene with no single focus is a finished photo, so nothing here looks
for one, and a crop is placed by a person or by an explicit position, never aimed at a guess.
Muk mostly does the real editing; an agent can do all of it, or the first half. Both turn the same sliders in the same
file, so work passes between them at any point.

## Decisions

| Decision | Why (evidence) |
|---|---|
| **Slider names, units and ranges are Lightroom's.** An edit reads and writes Lightroom XMP | Muk edits there: 42 of the sidecars we have hold real edits. Nothing new to learn, and an edit can move either way |
| **darktable 5.8 develops the raw** (demosaic, highlight rebuild, lens, profiled noise), run as a separate program | Opens the A6000 raws in 3 s on the CPU. RawTherapee 5.13 took 5 s, ART 1.26 8 s |
| **Our code does everything after that**, in linear light on floats | darktable's own agent interface cannot set masks, and one change there takes about 1 s. Masks, live sliders and agents need one engine that does all three |
| **Expert RAW is decoded here** | It is JPEG XL inside a DNG; darktable, RawTherapee, ART and LibRaw all refuse it |
| **No model judges taste.** The limits come from Muk's own slider values and from pixel measurements | Muk: vision models do not match my taste |
| **A slider Muk moved is locked.** Agents and `auto` leave it alone unless told otherwise | Human guidance must survive the next automatic pass |

## Contract

- **Never writes to a source photo**, and never overwrites an output it did not write itself (checked by hash).

  ```
  <shoot>/edits/<photo file>--<edit>.json          edits/DSC08094.ARW--main.json
  <shoot>/edits/log/<photo file>--<edit>.jsonl     every version, for undo
  <shoot>/primes/<stem>--<edit>.jpg | .tif         full size, sRGB; the .tif is 16-bit
  <shoot>/crops/<stem>--<edit>--<crop>.jpg
  ```
- **Every file leads back to its original.** The edit holds the original's sha256, its own id, version and parent, its
  crops and a list of outputs with their hashes. Each prime and crop also carries source, sha256, edit, version and crop
  box in its XMP (`dr:*`), so a file that was moved or renamed can still be traced (`book.origin`), and a moved original
  is found again by hash (`book.find_source`). `export.stale` lists outputs older than their edit. No GPS goes out.
- **Two people or agents cannot overwrite each other:** a save names the version it started from, and is refused if
  that is no longer the newest.
- **Small in memory.** One raw is developed at a time on the whole machine (file lock); the page keeps two photos open
  and renders one picture at a time, at screen size. Measured on 24 MP: 2.5 GB peak for our process. The darktable
  process beside it was not measured.
- **Neutral means neutral.** With no edit a phone JPEG comes out as it went in (at most 1 level of rounding).
- **Same edit, same pixels** at any size: every radius is a share of the frame, so the preview predicts the prime.
- **Order:** denoise mix, white balance, exposure, regional tone (highlights, shadows), dehaze, clarity and texture, light
  effects (halation, bloom, mist), tone curve, colour (mixer, grading, vibrance, saturation), sharpen, vignette, grain.
- **Masks** carry their own sliders and add up: subject, sky, any named thing (`tram`, `building`, `road`), near/far,
  brightness range, colour range, linear, radial, brush. Each can be inverted, feathered, limited to another mask.
- **Every slider has a hard range** (what it accepts) and a **usual range** (what a restrained edit uses: Muk's own 10th
  to 90th percentile where there is data). `auto` and agents stay in the usual range; outside it `check` says so.
- **`check` measures damage against the unedited photo:** new pure white, crushed blacks, colour that lost its shading,
  halos, added noise, smoothed-away detail, and greys that moved. It names the slider to pull back. It never says
  whether a photo looks good. A colour cast can be the point of an edit, so read that one as a note.
- **`auto`** starts from measurements and Muk's habits, then backs off until `check` is clean.

## Surfaces

`wonhee darkroom <action>`, the MCP tool `darkroom`, and a page (`darkroom serve`) with the sliders, masks, curves, before
and after, 1:1 view, starting points and export. How to use it: [production/darkroom.md](../production/darkroom.md).

## Measured so far (2026-12-26)

- **Against Muk's own exports** (same raw, same Lightroom settings, 12 photos, mean Oklab difference x100): 2 to 4.3 on
  11, 9.1 on the one built from brushes and strong colour wheels. The curve and slider strengths were fitted on those 11;
  photos left out of a fit scored 2 to 5.7. Clarity and texture strength are not fitted.
- **Expert RAW:** within 0.4 to 1.8 of the phone's own picture on 12 frames, 4 of them not used in the fit.
- **Speed on 24 MP:** first open 23 s (ARW) or 8 s (DNG), preview 0.35 to 0.9 s, prime 7 s (JPEG) or 9 s (TIFF).
- **Peak memory, darktable child included (2026-12-26, `scripts/darkroom_bench.py`, `capped 4 --`):** about 2.5 GB
  for the whole process tree on a 24 MP ARW; darktable's own share is about 2.1 GB of that (not measured before).
- **Guide caching (2026-12-26):** a slider move that doesn't feed the shared regional-tone/clarity/texture/haze
  guides (contrast, saturation, sharpen, curves, most mask sliders) now reuses the last 3 guide sets. Pixel-identical
  to an uncached render on 11 slider families plus a mask change (`tests/test_darkroom_engine.py`); cuts a warm
  render at 900 px from ~130-155 ms to ~90-110 ms when the guides are reused.
- **Page, Chromium, 1280x800, real 24 MP raw:** median slider-move-to-next-picture 58-64 ms, p95 up to ~490 ms (the
  first drag of a slider family after a reset pays a cold guide/pyramid rebuild); median move-to-sharp-landing ~210
  ms, p95 up to ~530 ms on the same cold case. Phone timing could not be reliably captured (synthetic CDP touch does
  not reproduce a real drag); phone **layout** was measured directly and is reliable: no overflow, photo keeps ≥52%
  of the screen while a slider moves, touch targets ≥44px, at 360x740/390x844/820x1180/1280x800.
- **Damage limits** come from stepping every slider on five photos (two night, one grey, one sunset, one phone JPEG).
  Inside the usual ranges only shadows 67 at high ISO (noise), whites 50, blacks -50, exposure +0.5, temp -30 and
  curve_highlights 34 (each on one to four of the five) crossed one. `auto` backs off when that happens.

## Not done

- Lens correction has not been judged by eye. AI denoise has not been tried. Banding and skin drift are not measured.

## Drift

- **`check`'s `plastic` measure can fire on a frame with no edit at all**, when the unedited frame itself has less
  fine detail than the formula's floor (0.3): a smooth sky, a flat wall, a soft gradient. The floor is applied only
  to the denominator of the before/after ratio, so a frame that is read as equally smooth before and after still
  scores as if detail had been lost. Reproduced in `test_check_false_positive_on_a_very_smooth_unedited_frame`
  (`tests/test_darkroom_service.py`); real photo texture does not trigger it. Left as is per the rule to leave
  `check.py`'s fitted numbers alone — Muk's subjectless, low-detail photos (sky, wall, environment shots he
  explicitly wants supported) are exactly the case this could false-positive on, so a fitted fix is worth doing
  before `check` is trusted on those.
