# Darkroom: raw photos into primes, by hand or by agent

Status: approved (Muk, 2026-12-26: "Plan, test, experiment, execute"; a direct ask, so outside the feature freeze).

## What it is for

A **prime** is the full uncropped frame, developed from the raw at full size, good enough to cut any format from later.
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

- **Never writes to a source photo.** An edit is `<shoot>/edits/<stem>.json`; a prime is `<shoot>/primes/<stem>.jpg`
  (full size, sRGB, quality 96, 4:4:4) or a 16-bit `.tif`. Format crops go to `<shoot>/crops/`.
- **Neutral means neutral.** With no edit a phone JPEG comes out as it went in (at most 1 level of rounding).
- **Same edit, same pixels** at any size: every radius is a share of the frame, so the preview predicts the prime.
- **Order:** denoise mix, white balance, exposure, regional tone (highlights, shadows), dehaze, clarity and texture, light
  effects (halation, bloom, mist), tone curve, colour (mixer, grading, vibrance, saturation), sharpen, vignette, grain.
- **Masks** carry their own sliders and add up: subject, sky, any named thing (`tram`, `building`, `road`), near/far,
  brightness range, colour range, linear, radial, brush. Each can be inverted, feathered, limited to another mask.
- **Every slider has a hard range** (what it accepts) and a **usual range** (what a restrained edit uses: Muk's own 10th
  to 90th percentile where there is data). `auto` and agents stay in the usual range; outside it `check` says so.
- **`check` measures damage against the unedited photo:** new clipping, crushed blacks, halos, noise, colour out of
  gamut, skin drift, banding. It names the slider to pull back. It never says whether a photo looks good.
- **`auto`** starts from measurements and Muk's habits, then backs off until `check` is clean.

## Surfaces

`wonhee darkroom <action>`, the MCP tool `darkroom`, and a page (`darkroom serve`) with the sliders, masks, curves, before
and after, 1:1 view, starting points and export. How to use it: [production/darkroom.md](../production/darkroom.md).
