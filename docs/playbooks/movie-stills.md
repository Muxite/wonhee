# Movie stills: how to choose (AUT-614)

The engine (`wonhee/edit/stills.py`, CLI `wonhee stills render|example|check`, MCP `stills`) takes any combination
of canvas, still shape, frame, text and look. This page is the part a spec can't teach itself: **which** knob to
turn for a given photo. Read the Drive study first (`content/toronto-movie-stills/inputs/movie-screenshot-caption-study.md`)
for the trend itself (why it over-performs, the three caption registers, what to avoid). This page is the how.

## The one rule

Pick the look for what's actually in the frame, not for the vibe you want. A look sells the illusion that the
photo was shot on film or tape; it reads as fake the moment it fights the light that's really there.

## Frame: bars, white border, or none

- **Black bars (letterbox)**: the strongest "film frame" signal. Use for night photos, cars, street scenes, anything
  candid — the classic reel-slideshow look (`hati.mu`, `dimas.siji`, `neilchh`). Default `frame/black-bars`.
- **White border**: the carousel "polaroid" read, asked about constantly in the comments (`mesq_ita`). Use on
  daytime, travel or friend-group photos where a hard black bar would feel too cinematic for the subject. Keep the
  border thin (24–40 px at 1080) — a thick one reads as a frame shop, not a technique.
  `frame/white` or `frame/cream-border` (the warmer, less sterile version).
- **None (full bleed)**: use when the photo is already close to the canvas aspect, or when a caption box in the
  lower third is carrying the "this is a still" signal instead of the frame (dedicated-tool carousels).
  `frame/none-bleed`.

## Still shape: how wide to crop

- **16:9**: the default cinematic crop. Works on almost everything; the horizontal crop alone is doing real work
  even before a look is applied (the study: "the horizontal crop is doing as much cinematic work as the text").
- **2.39 (anamorphic)**: wide, dramatic landscapes and skylines — reserve it for a hero shot, not every slide in
  a set, or it reads as a trick played once too often.
  **1.85**: a gentler, barely-there version of the same crop when 16:9 throws away too much of a portrait-oriented
  photo.
- **4:3 / 3:2**: a point-and-shoot or Y2K-digicam shape. Pair with a Y2K look (below) and camcorder overlays —
  the shape alone sells half the joke.
- **full**: no extra crop; use when the source is already the shape you want (a pre-cropped raw-edit slide).
- Zoom in (`crop.zoom`) only to drop a distracting edge; past 1.5x on a modest source trips the check's
  `upscaled` fail. Pick the photo with real resolution to spare before reaching for zoom.

## Look: match the light that's really there

| What's in the photo | Look preset | Why |
|---|---|---|
| Night, neon, wet streets, tungsten light | `look/night-film` (cinestill-800t) | Halation and teal shadows are built for real neon and tail-lights; on a flat daylight photo they look painted on |
| Bright flat daylight | nothing, or `look/faded-35mm` at low strength | The study: "bright flat daylight is the weakest substrate" for this whole format — don't fight it with a heavy grade, lean on the crop and the caption instead |
| A 2000s/2010s point-and-shoot moment: friends, a party, a close-up, anything candid and a bit messy | `look/y2k-digicam` | Hard flash falloff and crisp over-sharpening read as a real snapshot; wrong on a calm landscape |
| A screen, a monitor, an arcade/game photo, anything with visible pixels already | `look/crt-screen` | Scanlines and phosphor glow only make sense over something that was already a screen |
| A recording, a home-video feel, anything you want to feel "found footage" | `look/vhs-tape` | Chroma bleed and tracking band; small text and fine detail disappear under it, so keep captions large and simple |
| Muted, nostalgic, "this already happened" | `look/faded-35mm` | Lifted blacks and rolled-off highlights; the safest default when nothing else fits |
| Warm, golden-hour, a couple/friends moment | `look/warm-pink` | A light push, not a full grade — use when the photo's own colour is doing most of the work |

Water, signage and glass all hold specular highlights that a heavy grade clips or discolours first — check the
rendered slide's brightest spot before shipping a strong look on any of them; drop the strength (`"strength": 0.4–0.6`)
rather than the look itself if it's close.

## Text: which line kind, which register

- **Premise slide, always slide 1** when the post is announcing the technique itself (a new series, a trial reel).
  Skip it on a slide that's just adding to an established series — the premise line is a one-time cost per post,
  not per slide.
  - `justified` (shao.raf / hati.mu): a longer sentence, word-spaced to fill the line. Reads as "typed into a title card".
  - `tight_centered` (dimas.siji): shorter, punchier, more aphorism-shaped.
  - `typed_cursor` (tiragraphy): a short phrase with a trailing `|`, monospace. Reads as "being typed live"; keep it
    under ~6 words or the cursor reads like a glitch, not a typewriter.
- **Dialogue** (`kind: dialogue`): the best-performing register in the study (highest comment/like ratio). Use real,
  mundane exchanges with one true, specific number where you can (a price, a duration, a temperature) — that's
  the edge this account has that the generic aphorism accounts don't.
- **Narration**: first-person or third-person, one line. Use when a photo doesn't have an obvious second speaker.
- **`[sound effect]`**: a cheap, real texture device. One per set at most; it reads as a gimmick past that.
- **second_lang**: only when the second language is true to the place or the person in the photo, never decorative.
- Colour: white (`text/white-clean`) for operator/desk photos and daylight; yellow (`text/yellow-narrow`) for night
  and trip photos — it reads as "subtitle" instantly and survives bright frames better than white.
  `text/typewriter-amber` pairs with camcorder overlays and VHS/Y2K looks, never with a premise slide.

## Y2K / camcorder overlays

Turn these on together, not piecemeal — a lone REC dot with no timecode or date stamp reads as an afterthought.
A `4:3` or `3:2` shape plus `look/y2k-digicam` or `look/vhs-tape` plus the overlay block is the full bit. `date_stamp`
needs a real EXIF capture time or an explicit `date_stamp_text` — the engine refuses rather than inventing one; if
the photo's EXIF was stripped by an earlier edit, carry the original date forward by hand.

## Facts, person and the check

Every slide needs a `facts` entry: `{"true": true, "source": "..."}` for a sourced claim, or `{"ask_muk": "..."}`
when only Muk can confirm it (the project's standing rule — nothing in a subtitle is invented). Add
`"person": "recognizable"` to `facts` (slide- or photo-level) when a slide's subject is identifiable; the check
warns on it so a human catches it before it ships, same rule as every other photo project here.

Run `wonhee stills check set.json` (or re-point it at an already-rendered `out/` folder) before calling a set done;
a `fail` blocks hand-off. `over_twelve_words` and `over_two_lines` are warnings on purpose — a slide that trips
them isn't wrong, it's asking you to look at it once more before it ships.

## Four checks (AUT-675)

The Toronto posts (AUT-617, AUT-622) each passed review with a fault a session then fixed by hand. The check now
catches three of the four automatically; the fourth stays a reviewer line, deliberately, because no automatic
detector works on it (tried, below).

1. **Script match.** Pass `--script approved.txt` (one approved slide-text line per row) to `render`/`check`; any
   slide text that differs from the approved script is a `script_mismatch` fail printing both lines. A deliberate
   change is a row `approved text => new text :: reason`; the reason is required or it fails as
   `script_change_no_reason`. This is what would have caught the four reworded subtitle lines that got reported as
   "one wording trim."
2. **Text crossing the still's edge.** `text_crosses_edge` fails when a text box overlaps a letterboxed still's own
   edge without sitting fully inside it or fully outside it (in the bar) — the Y2K slide 8 fault, where text sat
   half on the photo, half on the bar.
3. **Cut subjects at the frame edge.** No automatic check: an MSER-based "text touching the exact border pixel"
   detector was tried on the real AUT-622 slide 10 case (the cut `O` of a sign) and does not work — it missed the
   real fault (dark night photo, the cut letter produced no MSER region at all) and fired constantly on ordinary
   scenery edges (sky, building lines, windows). Instead, `render`/`check` and the standalone `carousel` check (3,
   below) always write `edges.jpg`: each slide's four borders enlarged to the same width, in order, for a human to
   scan. The reviewer checklist (`wonhee-reviewer/ROLE.md`) now asks for one line per slide on what each edge cuts.
4. **Finished carousel: consistent, large-enough size.** `wonhee stills carousel FOLDER` (any tool, not just this
   engine) checks every slide image is the same size and at least 1080 px wide, and writes `edges.jpg` for check 3.
   This is what would have caught `darkroom crop --long 1080` giving an 864px-wide slide from a 4:5 portrait source
   (`long` limits the *long* side, so a portrait crop comes out narrower than 1080 — `darkroom crop` now warns on
   this itself when the result is under 1080 and `long` was given).

## Looks grade the photo, not the frame

By default a look stack only touches the placed still's own pixels; bars and border keep their exact colour
(a black bar stays `#000000`, pixel for pixel, under `night-film` or `y2k-digicam`). Set `frame.grade_frame: true`
when you want a tape style (VHS especially) to feel like the whole recorded frame is degraded, grain and all —
that opts the WHOLE canvas into the look, bars included, and is also what `under_look` lines need to make sense
(text drawn before the grade so the look's artifacts sit on top of it too).

## Subtitles default to the photo, not the bar

`over_photo` is the main style: text sits on the still itself, baseline at ~88% of the still's own height (the
convention in all four reference accounts), anchored to the still's placed box even when it's letterboxed inside
a taller canvas. `lower_bar`/`upper_bar` are the deliberate variant (and `over_photo` is the default; text also defaults to a soft scrim + shadow so it stays legible on bright photo), for a dedicated caption strip.

## Known limits (round 2)

- No CJK/emoji glyph fallback yet: a `second_lang` line in a non-Latin script needs a role whose font actually
  covers it, or `check` flags `missing_glyphs`. `wonhee/edit/text.py`'s per-run CJK font selection is the pattern
  to port in when a real post needs it.
- A two-photo slide's `over_photo` text anchors to the second (bottom) still, not a per-photo position.
- `timecode` and `tape_counter` only draw with a real given reading (`timecode_text`, `tape_counter_n`); they
  refuse, like `date_stamp`, rather than invent one. `clock_offsets` corrects a camera clock known to be
  wrong before it's used as the date stamp.
