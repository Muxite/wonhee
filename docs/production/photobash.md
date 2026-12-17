# Photobash

Several photos in, one finished picture out. Contract: [DESIGN.md](../DESIGN.md) row *Photobash*. Engine
`wonhee/art/photobash.py` (no DB, no model, CPU), CLI `wonhee photobash`, MCP `photobash`.

```bash
uv run wonhee photobash a.jpg b.jpg c.jpg --style noir --seed 3 --out data/photobash/x.jpg
uv run wonhee photobash a.jpg b.jpg --spec my.json --out x.png      # full control
```

`--style` (`dream`, `noir`, `print`, `glitch`, `film`) draws a seeded plan: image 1 is the base, the rest become
masked layers (ellipse, blob, stripe, rect, diamond, fade; random position, rotation, torn edge, blend). Change
`--seed` for another arrangement. The resolved spec lands in `<out>.json`: edit it and pass it back with `--spec`.

Spec: `size`, `seed`, `palette`, `base {image, fx}`, `layers [{image, mask, at, scale, rotate, feather, torn,
blend, opacity, fx}]`, `finish [fx]`, `post [{op, amount}]`. An `fx` item is `{effect, params?, opacity?, blend?}`
where `effect` is any art effect (`python -m wonhee.art list`; looks are `grade-*`). Blends: over, screen,
multiply, add, overlay, softlight, difference. In `base` and layers the effect sees that photo; in `finish` it sees
the composite. Grading stays in the art library's looks, never here.

## Realistic scenes

**Point first:** the collage above wants the seams to show. `photobash scene` wants them gone: cut a subject out of
one photo and make it look shot in another. On 98 ground-truth cases it brings a relit subject back closer to the
truth (fMSE median 369 → 307, better in 80%); on 6 CC0 scenes a naive paste passes 0 of 6 checks (2 fail, 4 warn),
the full pipeline 3 pass + 3 warn and 0 fail. What it still cannot do: invent the right exposure for an element, see
through glass, or pick the sun's direction for you (see *Known flaws*).

```bash
uv run wonhee photobash example --out data/projects/x/scene.toml   # a commented spec to edit
uv run wonhee photobash scene data/projects/x/scene.toml --out data/projects/x/out.jpg   # a clip plate -> .mp4
uv run wonhee photobash check data/projects/x/scene.toml --out data/projects/x/sheet.jpg # naive vs full + numbers
uv run wonhee photobash cutout photo.jpg --out cut.png [--model birefnet]   # RGBA, decontaminated edge
uv run wonhee photobash bench                                                # the CC0 benchmark + trial log
```

MCP `photobash_scene(action, target, out, model, sheet)`; node `photobash_scene` (images → image + report; `plate`
and `image` are indexes into the images). `mask_cutout` v2 uses the same refine + decontamination.

| Stage | What it does | Knobs (spec) | Why this way |
|---|---|---|---|
| **cut-out** `composite/matte.py` | BiRefNet (lite default, `birefnet` full) at 1024 px on the CPU; confident pixels snapped, the soft band re-solved by a guided filter on the full-res photo; blur-fusion foreground estimate pulls the old backdrop out of the fringe | `matte` (`birefnet-lite` `birefnet` `object` `person` `alpha` `text:<what>`), `mask` (a file), `refine`, `decontam` | an alpha alone keeps the old background's colour in every edge pixel (the white rim); F in I = aF + (1-a)B removes it. Cached under `<home>/cache/matte` |
| **placement** `place.py` | foot point + height; or horizon + real height (ground-plane rule: px height = (foot − horizon) · real / camera); or four corners (homography). Premultiplied warp, area pre-shrink; foot = bottom of the solid subject | `place.at` `height` `horizon` `real_height_m` `camera_height_m` `quad` `rotate` `flip`; `occlude` (depth: nearer plate pixels go in front) | the horizon rule makes two people on one road agree in size without guessing numbers |
| **harmonize** `harmonize.py` | white balance: shades-of-grey illuminant, von Kries gain in linear light at `wb` 0.5; grain added to match the plate's noise floor (or a bilateral smooth when the element is the noisier one); softness matched by a re-blur defocus estimate | `harmony.wb` `illum` `wb_ref` `grain` `blur`; `tone` + `tone_mode` (`mean` `high` `edge`), `saturation`, `shade` (all 0 by default) | measured, see below: only white balance helped; every "pull it toward the surroundings" transfer hurt |
| **ground** `ground.py` | contact shadow (bottom slice squashed onto the foot line) and cast shadow (the alpha projected away from the light, blur and fade growing with distance), both multiplied in linear light with the plate's own shadow tint; light wrap on the inner edge | `shadow.azimuth` (where it points: 0 right, 90 toward camera, −90 away) `length` `cast` `contact` `softness` `tint`; `wrap` | an object floats without darkening under it; a painted-black shadow looks fake, a tinted multiply does not |
| **check** `check.py` | per layer: lightness gap (gross only), cast gap, **halo** (edge pixels' distance from the compositing-equation segment), grain (log2 ratio), blur (px), matte holes / specks, overflow → pass / warn / fail | `LIMITS` in the module | numbers a reviewer can trust without a vision model's opinion; the sheet shows chips on the picture |

A clip plate: cut-out, placement, grade and shadow are fitted once on the first frame, then each frame only darkens,
composites, wraps and gets fresh grain, 4 frames at a time in threads. A layer with `track = "track.json"` (from
`wonhee track`) follows the tracked box.

### Measured (2026-12-17, jifan, CPU only)

Ground truth (iHarmony4 construction, `bench.py`): 60 CC0 photos, each subject cut out and relit (±0.7 stop, white
balance tilt, saturation ×0.6–1.5, gamma 0.75–1.33; 2 seeds, 98 usable cases), then harmonized back with the rest of
its own photo as the plate. Error is in the subject only.

| variant | fMSE median | fMSE mean | ΔE ×100 | better than before |
|---|---|---|---|---|
| before (the relit paste) | 369 | 493 | 6.12 | — |
| Reinhard (OKLab mean/std to the plate) | 3033 | 3982 | 17.37 | 6% |
| **default (wb 0.5, shades-of-grey)** | **307** | **438** | **5.77** | **80%** |
| wb 0.5 grey-edge | 326 | 479 | 5.93 | 67% |
| wb 1.0 | 347 | 465 | 5.87 | 62% |
| tone 0.5 (lightness toward the ring) | 911 | 1248 | 9.55 | 31% |
| tone 0.25 from edge energy | 316 | 521 | 6.11 | 50% |
| saturation 0.25 | 304 | 461 | 5.80 | 76% |

Scenes (`SCENES` in `bench.py`, 6 pairs): naive paste (IS-Net mask, no refine, no decontamination, no grade, no
shadow) vs the full pipeline. Results, sheets and timings: `bench/results.json`, `bench/sheet.jpg` in the project
folder (Drive `content/photobash/`). Third-party photos never go in git, so the sheet lives there, not here.

Timings on jifan (16 cores shared with other jobs): BiRefNet-lite 8 s a photo cold (cached after), full BiRefNet
~3x that; a 1600 px scene with a cached matte 3–8 s, most of it the edge decontamination and the checks.

### Known flaws (say these before anyone else finds them)

- **Exposure is not solved.** No statistic of the surroundings tells you how bright an object should be; the bench
  proves the obvious ones make it worse. Set `tone` by hand when you know the element was shot darker.
- **Glass and smoke.** Matting models output opacity, not refraction: a glass vase keeps its old background.
- **Light direction is yours to give.** `shadow.azimuth` defaults to −30°; nothing reads the sun off the plate yet.
- **Big skies bias white balance.** The scene illuminant is read on the whole plate; a frame that is half blue sky
  cools the element a little (`wb_ref = "ring"` or a lower `wb` helps).
- **Clips:** tested on synthetic clips only; a moving camera without a `track.json` leaves the element pinned.
- **Fur and hair on busy plates** still warn on halo (dog on meadow: 3.2 vs 4.6 naive).
- **The grain estimate reads fine texture as noise** (pug fur on a clean white floor warns on grain; smoothing it
  would smear the fur, so nothing is done).
- **Blur is read from the ring**, so an element placed on a sharp table in front of a soft background picks up the
  background's softness (the vase scene).
