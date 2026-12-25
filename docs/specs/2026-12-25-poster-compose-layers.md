# Poster compose layers (AUT-461)

Status: approved 2026-12-25 (Muk, via AUT-460/461). Generalizes the "here we go" hackathon-poster one-off scripts
(matte.py, prep2.py, meas.py — not committed; see the project's `data/projects/2026-12-25-here-we-go/`) into layer
kinds on the existing `compose` engine (`wonhee/edit/compose.py`), per DESIGN.md "Poster layers".

## Why extending `compose`, not a new engine

The posters are a canvas plus ordered layers — exactly `compose`'s model. The one-offs reimplemented placement,
palette and text that `compose` already has. What they added, and what's new here, is: an art effect run inside a
photo layer, dot-matrix typography, and logo-aware masking/placement. Those become layer fields, not a parallel
renderer, so every existing template keeps working and gains them for free.

## Fields added to `Layer` (edit/compose.py)

- `effect: str | None`, `effect_params: dict | None` — for `type == "photo"`: after the photo is fit into its box
  (cover/contain, cutout alpha already applied if any), run its RGB through
  `wonhee.art.compose.render_effect(effect, source=content, ...)` (any registered effect: `dither-photo`, grades,
  etc.), keeping the content's own alpha, before the shape mask and outlines are cut — so the effect sits inside
  the same crop/shape pipeline as a plain photo, and still composites correctly with a cutout.
- `type: "dotmatrix"` (alongside the existing `photo | pattern | shape | sticker | text | band`): draws
  `wonhee.art.dotkit.text_matrix(content, ...)` as square dots scaled to fill the layer box height, colour from
  `colour` (or `pal:N`). A blocky title without hand-drawing dots.
- `mask: Literal["subject", "logo"] = "subject"` (photo layers, read by `cutout` / `focus: subject`): `"logo"`
  swaps the rembg subject model for `edit/mask.py:logo_mask`, a corner flood-fill against the photo's own
  background (near-flat or gradient), so a vector/flat logo on a non-transparent background gets a clean alpha
  without a person/object model. The already-existing `outlines` field draws a clean stroke around that mask.
- `shape: "logo"` + `logo_src: int | None` (photo layers): the layer's clip shape is another input image's logo
  mask (via `logo_mask`), not a `shape_mask` primitive. Reuses the existing subject-in-shape zoom-to-fit loop in
  `_photo` (the one that keeps `focus: subject`'s box inside a built-in shape) against this arbitrary mask, so a
  face/cutout can centre inside a logo's own hole by the logo's measured bounding box, not eyeballed offsets. This
  is a generalist capability (tested, and demoed on the unrelated-input proof) — the real "here we go" posters
  turn out not to need it: their subject is a plain rectangular cutout, with the decorative mark layered
  separately behind it, same as the original one-off scripts (`source/README.md`'s `meas.py`/`q.html`), so the two
  real renders don't set `shape: "logo"`.
- `safe_zone: bool = True` (text-like layers: `text`, `sticker`, `dotmatrix`, caption/word layers): `false` opts a
  layer out of the IG button/caption auto-nudge in `safe_box()`, which exists for spoken-caption reels where a
  viewer's thumb covers the bottom strip. A full-bleed static poster title/subtitle/CTA needs its own hand-placed
  box instead, so the template sets this `false` on them.

## Template

`compose_templates/hackathon_poster.json`: slots `canvas_w`/`canvas_h` (1080x1350 for a feed post, 1080x1920 for a
story/reel cover — one spec, two canvas sizes), `palette`, `bg_photo` (+ `bg_effect_params`, run through
`effect: "dither-photo"` as a full-bleed backdrop layer), `logo` (photo index, `mask: logo`, `cutout: true`, so the
decorative mark gets a clean alpha with no stray background rectangle), `subject` (photo index, plain `cutout`,
no shape-clipping — see above), `title` (`dotmatrix`, `safe_zone: false`), `subtitle`, `cta` (sticker, both
`safe_zone: false`).

## What `photobash cutout` / `dither-photo` alone could not do (measured, see the project's `outputs/compare.md`)

- `photobash cutout` layers photos with masks and blends but has no logo-aware alpha (its masks are geometric:
  rect/ellipse/diamond/stripe/blob/fade) and no measured "centre a cutout inside this exact logo hole" — it was
  built for photo-on-photo collage, not photo-inside-a-vector-mark.
- `dither-photo` is a source → one quantised image effect; it has no layering, text or shape clipping, so a title,
  photo and logo over it needed `compose`'s layering anyway. Running it as a photo layer's `effect` keeps its
  crop/shape pipeline rather than reimplementing placement around it.

## Lossless check

Each job A render is compared to its original hackathon poster by crop (logo region, title region, subject
region) and by palette-distance stats, in the project's `outputs/`; a comparison that shows the generalist layer
reads worse than the original in some way is reported, not shipped as a silent regression.
