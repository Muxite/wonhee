# Footage reels: how to make one (the dayinlife method)

The dayinlife reel ([Instagram](https://www.instagram.com/reel/DgxfEmWoNtC/), posted 2026-12-10, v14, 50.5 s) beat
our other posts: about 5k viewers and 20 follows. Muk: "this is what we want". This page is how to make the next one
with `wonhee cut`. The plan and the phases still to build are in
[plans/2026-12-13-footage-editing.md](../plans/2026-12-13-footage-editing.md); the project that taught all of it is
`data/projects/2026-12-03-dayinlife/` (read its `STATUS.md` and `work/v8_method.md`).

## The project layout

```
data/projects/<date>-<slug>/
  STATUS.md            what it is, the current version, how to re-render (the hand-off)
  broll/               raw clips from Drive, untouched; nested folders kept as they are on Drive
  work/edit.json       THE edit (one per version: work/v15/edit.json …)
  work/pre/            screens pre-cut with blur (cut screens)
  outputs/vN/          <name>_vN.mp4, _preview.mp4, _contact.jpg, _clicks.mp4, NOTES.md
```

Drive mirrors it: footage under `content/<slug>/` (read-only to us, sub-folders allowed), renders under
`content/<slug>/outputs/vN/` and never deeper. Use `scripts/drive_safe.py` only:

```bash
scripts/drive_safe.py pull <slug> data/projects/<date>-<slug>/broll --all   # nested folders too, outputs/ skipped
scripts/drive_safe.py push data/projects/<date>-<slug>/outputs/v3 <slug>/outputs/v3
```

## The loop

1. **Scan** what was shot: `wonhee cut scan broll/` writes `broll/footage.json` and prints one row per clip in
   shooting order: real start time (Samsung names are local, Pixel names are UTC), duration, rotation, fps, mean
   luma, sharpness, change, and flags (dark, soft, very busy, dead spans). Rescans read only new clips.
2. **Script before you build** ([playbooks/storyboard.md](../playbooks/storyboard.md)): time, shot, line per
   card. The lines are editorial, not a transcript: one fact per card, Muk's own facts (never invent anything about
   his work), plain words, no hype ("Using AI to build AI to build AI" read as cringe), at most about three light jokes.
   Muk sees the script first.
3. **Find what's missing.** List each component a beat wants in `edit.json › needs` (`want`, `kind` film or
   visual, `framing`, `seconds`, `why`). `wonhee cut needs work/edit.json [--search]` says which ones the footage
   covers (SigLIP shot search; index clips with `wonhee shots index` and hold the GPU lock) and writes the rest as
   one shot request for Muk ("If you could add 1 clip of …, framed …, about 2 s, it would …") and questions for the
   Muse consultant (screen recordings, archive or licensed visuals). Send Muk the shot requests in one message.
4. **Pace.** `wonhee cut pace work/edit.json` fails any card a viewer can't read: the line must be fully up
   for 0.6 s + words / 3.2 after the type-on, ≤ 14 words, ≤ 2 shots. `--fit --slack 0.7` tightens long cards by
   speeding the whole shot up (Muk, v13: "I'd rather play a longer video made into a sped-up clip than a regular-speed
   cut out of the same longer video"). Cards run 2 to 5 s; dayinlife ended at 16 cards in 50 s.
5. **Exposure, then one look.** `wonhee cut match work/edit.json --keep <dark closer>` sets each shot's gamma toward
   the same mean luma; then ONE look for the whole reel in `style.looks` (Filter knobs as in `wonhee filter`, plus
   texture: sharpen 0.35, vignette PI/7, no grain, no bloom, which is what shipped). Dark clips get `"enh":
   ["nlmeans"]`, banded skies `"deband"`.
6. **Private screens.** Every screen with internal names gets a `pre` entry (blur rect, sigma, keeps for the one line
   that is the joke, tracked); `wonhee cut screens work/edit.json`, then use `"src": "pre/<name>.mp4"`.
7. **Render** `wonhee cut render work/edit.json` (`--only 3 7` redoes just those cards), then sound:
   `wonhee cut audio work/edit.json --src outputs/vN/x_vN.mp4 --dst outputs/vN/x_vN_clicks.mp4` (low rounded keys
   under each type-on, ambient lifted, no loudness normalisation; Muk adds music in Instagram).
8. **Check in motion** against the last good cut: `wonhee breakdown new.mp4 --golden old.mp4`, watch the
   side-by-side. Stills don't judge anything that moves.
9. **Review with Muk:** the preview, the contact sheet and the beat list (time, line, clip, speed, seconds) in one
   message with at most two questions, each with a default. Gemini persona reviews are a second opinion: check every
   claim against frames, and never let one overrule a line Muk wrote.

## Caption display (what shipped)

Figtree, the time typed first (67 px, bold) then the line (57 px), white with a soft shadow (0.9, radius 7), no box,
centred at y 520 of 1920. A soft 0.35 box only on busy or bright backgrounds (screens, sky). Type-on 0.6 s.

## Measured

- **Lossless check (2026-12-13):** the v14 edit rendered by `wonhee cut` against the delivered v14: see the plan's
  result section.
- **Reference pacing** (`wonhee breakdown`, shots / seconds): ours 22 / 50.7; references Muk sent on 2026-12-13:
  stay-home vlog 50 / 79.2, Jensen explainer 61 / 75.9, cafe clip 7 / 19.8, others 6-10 shots in 12-16 s. The long
  references cut about twice as often as we did (1.3-1.6 s a shot vs 2.3 s) and pull in outside visuals (news,
  interviews, archive), which is why `cut needs` exists.

## Subtitle management: lessons from a reference (content 123, 2026-12-13)

Muk sent [@celfstudies' Tokyo day-in-the-life](https://www.instagram.com/reel/DgPh_4EgYj-/) (5.9M plays, 18.7 s, 13
shots): "beyond what I'm expecting, but there are things to learn … intelligently spacing or editing or choosing what
is on screen at a given moment is important for comprehension." Read at 4 frames a second; what it does with words:

1. **Words have fixed homes.** A brand line ("vlog / day in my life ★") sits top-left for the whole reel; the time
   and a label sit right-aligned on the right, at the same height on every beat. The eye never searches, so it
   reads the picture and still catches every label.
2. **Labels, not sentences.** Every beat label is 1 to 3 words: "Get Ready", "Breakfast", "Train", "Shop, Shop,
   Shop", "DINNER", "Editing 🍵", "Pass Out". The time does half the work.
3. **Text is decoupled from the cut.** A label stays up for about 3 s while 2 to 4 shots cut under it (1.4 s a
   shot). "TOKYO" builds letter by letter across four shots. Because the words don't reset at each cut, the shots
   can be far faster than a sentence could be read.
4. **Spoken words are shown big, one or two at a time, timed to the voice** ("DOMAIN", "EXPANSION"), and placed
   behind the speaker so the face stays clear. Only the words that carry the line are shown.
5. **Text never covers the subject.** Corners for the running labels; behind the person for big words; the middle
   stays the picture's.
6. **The text system closes the reel:** the brand and label pair turns into "good ★ night" on the last shot.
7. Picture moves worth learning (P3): white cut-out wipes of the subject between shots, photos popping in over a
   shot, a picture framed between the fingers, a sped-up lock-off of food disappearing.

**Default stays the centred typed caption** (Muk, 2026-12-13: "center is default"); the corner layout is an option a reel picks on purpose.

What changed in the toolkit: `style.layout = "hud"` draws lesson 1 (brand line left, time and label right, inside
the IG safe zone), and the pace gate for it allows 3 words and 6 shots a card (lessons 2 and 3). Demo: the v14 cut
with corner labels, `outputs/v14-hud/` (same shots, only the words changed; compare with v14 side by side).
Still to build: word-timed big subtitles behind the speaker for talking clips (lesson 4, uses `speech_subs` word
times and the `text_behind` mask), a label that spans several cards (lesson 3 beyond one card), and the closing
transform (lesson 6).

## Grading: beyond one look (Muk, 2026-12-13, with 7 reference photos)

> "we can think of how we can move beyond constant color grade, per clip color grade, and advanced color grading where
> we can adjust for issues in the video. for example the phone camera sometimes readjusts the exposure … the AI system
> should be able to recognize and select/propose deliberate filtering and editing and masking in order to make its
> results better."

### What the photos do (lighting and framing, read from the frames)

| Photo | What makes it work | How we get there from phone footage |
|---|---|---|
| Crown on black | Direct flash: the subject is bright and the background falls to pure black, so nothing competes. Sparkle on the stones and sequins | Subject mask, then crush and desaturate the background; a gentle highlight lift on the subject |
| Street at night, green hoodie | Phone flash at night: lit face against a dark street with warm bokeh lights. The light falloff does the separation | Same as above, softer: darken and blur the background but keep its lights as bokeh |
| Backstage, white outfit | Flash in a dark corridor: cool, candid, the white outfit glows | Lift the subject a little, keep the background dark and cool |
| Tea party (3) | One designed palette for the whole set: cool lavender and blue, lifted blacks, soft diffusion, fine grain, pink skin. Every photo of the set matches | A reel-wide look with a named palette, then per-shot matching to it, not to "neutral" |
| IU poster | Deliberate blur: the shoulder and dress are smeared by a slow shutter while the eyes are sharp. Green and orange are complementary; grain adds texture | Selective blur (motion or lens) outside the subject's eyes; a two-colour palette chosen on purpose |

The lesson in one line: **separation and intention.** The subject is separated from the background by light, focus or
colour, and anything "wrong" (blur, black, grain) is chosen, not left over.

### The grading ladder

1. **Fix problems inside a clip** (adaptive, measured). Phone auto-exposure pumping: `wonhee cut steady clip.mp4`
   measures the camera's exposure frame by frame (the brightness change most of the picture shares) and cancels the
   fast swings (0.3-2 s re-metering) while keeping slow real changes, like walking into daylight. Default strength
   0.85 leaves a trace, so it stays "very minor" rather than frozen. `cut scan` flags clips that pump.
   Measured on the 6:52pm dark-room clip (20261203_123954): the worst 1 s swing went from 0.253 to 0.044 (log luma),
   largest correction 16%. Still to build: white-balance drift, noise in dark clips chosen per clip, focus hunting.
2. **Match shots to each other:** `cut match` (exposure). Still to build: white balance and skin tone across
   shoot days.
3. **One look for the reel:** `style.looks` (a palette and a curve, like the tea-party set).
4. **Deliberate moves, proposed per shot:** built as shot effects, below. Nothing ships unless it beats the plain
   grade in motion.

## Shot effects (`vfx`) and the look proposer (Muk, 2026-12-13, with 15 more reference photos)

> "theres also effects like zoomblur, soft light etc that are good and effects worth replicating … the ability to
> 'relight' would be very cool. all sorts of techniques, CV systems should be avail."

What the second set of photos does:

| Photo | Effect | Step that makes it |
|---|---|---|
| Food in Muk's story (Dec 2) | Zoom blur around a sharp plate, rainbow prism fringes, soft glow | `zoom_blur` + `prism` + `soft_light` (preset `dreamy`) |
| Night tower, "vintage preset" (Dec 6) | Milky blacks, halation and bloom on the lit windows, colour fringes, grain | `filter` with fade, halation, bloom, glow, aberration, grain (preset `vintage`) |
| Flash portrait on the stairs, earphones selfie | On-camera flash: bright, flat, neutral face; the room falls off | `flash` (preset `flash`) |
| Idol grid, stage shot, elevator selfie | Soft beauty light, background defocused or dark, a warm key | `separate` + `relight` + `soft_light` (preset `portrait_soft`) |
| Cherry blossom on blue, mountain in cloud shadow | One subject against a plain dark or saturated field | `separate` with `object` masks (preset `spotlight`; `moody` for a person) |
| Port, CN tower, office monitors | Clean daylight grade, dehaze, depth of field | existing grades and `filter` knobs; depth blur is not built |

**Steps** (`wonhee/edit/vfx.py`, run frame by frame, in order):

| Step | What it does | Main knobs |
|---|---|---|
| `zoom_blur` | Radial blur; the middle `keep` share of the frame stays sharp | `amount`, `keep`, `cx`, `cy` |
| `prism` | Red, green and blue pulled apart toward the edges, plus a faint rainbow ghost | `amount`, `keep` |
| `soft_light` | Orton / pro-mist: a blurred copy in soft-light blend, highlights bleed a little | `amount`, `radius`, `lift` |
| `separate` | Background darker (`dim`), defocused (`blur`) or greyer (`desat`); the subject untouched. The blur is weighted so the subject does not bleed a halo | `dim`, `blur`, `desat`, `kind` |
| `flash` | Subject up about a stop, shadows filled, colour neutralised, a little sheen; the room falls off with distance from the subject | `amount`, `falloff`, `kind` |
| `relight` | A key light from `angle` degrees (0 right, 90 above, 135 upper left). The shape is a soft dome from the mask plus the subject's own shading; lit side warmer, far side a touch cooler | `amount`, `angle`, `warmth`, `kind` |
| `filter` | Every `wonhee filter` knob on video; grain re-seeded per frame so it moves | `knobs`, `intensity` |

Masks: `kind` is `person` or `object` (the CPU ONNX models in `data/models`), `subject` (both: a person and what they
hold; the person model alone dropped the burrito in Muk's hand and blurred it), or `center` (a soft ellipse, no model).
The model runs on every 6th frame at 512 px, masks in between are interpolated, edge-guided on each frame and choked
by 1.2% of the long side, so they neither flicker nor lag much, and a darkened room meets the hair instead of leaving
a bright rim (seen on the chips clip before the choke). On the dark-room desk clip `flash` read as real flash.

**Proposing** (`wonhee cut looks clip.mp4 --at 1 --dur 3`): measures the middle frame (brightness, share of hot
light, warm colour, faces with the YuNet detector, how much of the frame one object fills) and renders the original
plus four stacks side by side, labelled, with the reason for each. Rules: a face in a dark frame gets `flash` first;
a face never gets `zoom_blur` or `prism` (they bend the face at the edge); warm, face-free frames (food) get `dreamy`
and `zoom_punch`; `spotlight` only when one object fills 5-50% of the frame; night with bright lights gets `vintage`.
The person mask alone is not trusted to mean "a person": it fired on white plates and tablecloths.
`--stack dreamy,vintage` forces the choice.

**Using one:** put the stack on the shot in the edit, `"vfx": [{"fx": "zoom_blur", "amount": 0.45}, ...]`, or a
preset's steps from `vfx.PRESETS`. `cut render` runs that shot's span through it once into `<work>/vfx/` (cached by
source, span and stack); the rest of the card pass is unchanged. `wonhee cut fx clip.mp4 --stack dreamy` writes one
clip with a preset or a JSON stack, to look at alone. Speed at 1080x1920 on this box (measured 2026-12-13): the
steps take 0.2-0.35 s a frame each (zoom blur 0.17, prism 0.21, soft light 0.24-0.33); a 2 s `flash` shot (58 frames,
person and object masks) took 59 s end to end, so budget about a minute per 2 s of masked shot. `cut looks` works at
360 px wide and takes 30-45 s for 2.5 s of clip.

Not built yet: depth-aware blur (needs a depth model on the GPU), relighting from a real normal map, face-only
beauty retouch, motion-tracked effects that follow an object across a pan.

## Beat cuts (trend reels)

A trend reel (the wake-up format, a flex montage, anything cut to a trending sound) is not a caption-card edit. Build
it with `wonhee cut beats spec.json`, never a hand-rolled script: on wakeup-christmas (AUT-261) the maker wrote
seven, spliced the music into a skipping loop and faked zoom blur with frame averaging. The spec format is in the
docstring of `wonhee/edit/beats.py`; the wakeup-christmas v7 spec (`data/projects/2026-12-13-wakeup-christmas/work/v7_beats.json`)
is a worked example and re-renders v7 with the same 326 frames (one frame truer to the beat: v7's food started a
frame early).

What it gives you, and why (measured on the trend refs, [insta-2026-12-13.md](../references/insta-2026-12-13.md)):
- **One take of the sound.** The bed is the source trimmed and faded, never spliced. Muk adds the trend sound in
  Instagram anyway; the bed is for timing and the preview.
- **Cuts on the beat that don't drift.** Shots are given in `beats` (or seconds); frames are rounded once from the
  cumulative time.
- **A measured beat, not a typed one.** `"beat": "auto"` measures the bed from `audio.in` (`wonhee cut grid song.m4a
  --at IN` prints the same on its own: BPM, first beat, kick/snare/hat hits, energy sections, and the 1-3 strongest
  kicks, the only places for a full-frame impact). Every render writes `on_beat` in plan.json: each boundary's
  distance from the nearest beat or half beat and from the nearest real hit, in frames; the command lists the ones
  past 3 frames. A weak grid (sparse trend sounds, tempo changes) says so: then time cuts to the hits. Check a reel
  made elsewhere with `wonhee cut grid song --at IN --src reel.mp4` (cuts from the shot detector: dips and fades are
  missed). Method from video-shotcraft (least-squares grid, 0.5x/2x check, render-back check). On the wakeup ref
  it reads 65.35 BPM (hand grid: 65.0) and puts the second-strongest kick at beat 5, 4.64 s: the drop.
- **Captions you can read on every frame.** Every render measures each caption against the pixels really behind it
  (4 samples a second plus every frame deep in a dip) and puts the verdict in plan.json `legible`: under 3:1 is FAIL
  in the command's output, under 4.5:1 a warning, each with the fix (a stroke or backing of the opposite colour). White
  letters over a dip to white need a solid stroke: drawtext's default 45 % border reads 3.2:1 there. Check a reel made
  elsewhere with `wonhee cut legible preview.mp4 --ref blank.mp4` (the same render without captions).
- **Dips with the caption swapped on the peak.** `"out": "white"` or `"black"`. Give `"dip": [up, hold, down]`: those
  are the exact visible frame counts the ledger measures. The old `[up, down]` form measures (up-1) / 1 / (down-1),
  so v8/v9's `[3, 3]` came out 2 / 1 / 2, a third of the refs. Measured at 30 fps (`wonhee study`, 2026-12-13): the
  wake-up source reel (silvan) is black 6 / 1 / 6 on every bar; ref #2 (DeZOeh) is white about 5 / 3 / 5.5 under a
  vignette (`"dip_vignette": 0.615`); DgsF31 and 103 are white 6 / 1 / 6. The caption changes only on the full colour.
- **Letterboxed inserts.** `"crop"` the picture rows out of a reference, `"fit": "width"`, `"bw"` for the B&W
  template's contrast jump (the refs' insert reads contrast 87-106 against 60 for the footage).
- **Per-shot looks.** `intro_blur` (zoom blur resolving over the first frames; `"kind": "vertical"`, `"frames": 9`
  is the wake-up insert's vertical smear in), any `vfx` stack, `gamma`, `push`,
  and `ffgrade` for an ffmpeg grade.
- **Heavy captions in the IG safe zones, and a silent blank.** `"caption": {"engine": "pil", "font": "Archivo-VF.ttf",
  "axes": {"wght": 900}, "size": 112, "stroke": 11}` draws white text with a thick black stroke (the refs' look; `\n`
  breaks lines) over the dip. Each box is moved out of the top 7.5 %, the right 13 % rail (37-86 % of the height) and
  the bottom block from 79 % (the numbers in [watchouts.md](watchouts.md)), reported in `plan.json`, and
  `captions_ui/` gets one frame per caption with the zones tinted red. `"blank": {"captions": true, "audio": false}`
  gives a blank with the captions and no audio stream, for a sound Muk syncs in Instagram (v11).
- **`events.jpg`**, the frames around every cut and dip, numbered. Attach it: a reviewer watching at about one frame
  a second misses 1-6 frame events (Muk, 2026-12-13: "low sampling rates are ineffective when we have features that
  might appear for 0.2s").

Then check the sound: `wonhee cut listen <blank>.mp4 --ref <the bed's source> [--ref-in S]` places every half second
of the reel's audio in the source and fails on a splice or a loop; it also lists voices in the bed.

**Recognising the trend's clip.** A trend is a sound plus a clip everyone reuses (the wake-up trend: a B&W
letterboxed male-model insert on the drop; write-up in `data/projects/2026-12-13-wakeup-christmas/TREND_CLIP.md`).
`wonhee study <ref>` names the clip and places it against the music and the frames. Find it in the references before building: refs that share our sound
(compare their audio with ours) show where the clip sits against the music, and the clip itself can be lifted from
the cleanest ref (no caption, no handle over it) with `crop`. Place it at the same point in the song as the refs do.

## Good moments

```bash
wonhee shots moments FOLDER --top 120                 # ranked list, into data/moments/<folder>-vN (new each run)
wonhee shots moments FOLDER --top 40 --labels mine.txt # a day with its own CLIP labels, no code change
```

Finds good moments in a folder of raw clips (nested folders OK), so a person reviews a ranked list of 20-moment
contact sheets instead of the footage. Extends `analyze/footage.py` (`walk`, `probe`), not a second index. Two
stages (`wonhee/analyze/moments.py`): `extract` decodes each clip once (full at 4 fps up to 12 s, else its own
keyframes, or 1 fps if those run thin) and measures motion, a YuNet face box and 4-point pose (roll, yaw, mouth
width/height), 0.25 s sound-energy jumps and CLIP vectors at 1 fps, cached per clip under `data/moments/cache`;
`rank` turns those into a score per clip (each signal ranked within its own clip, summed by a fitted `COEF`), takes
one peak every `GAP` (4 s) per clip, and keeps the global top N after discounting a clip's j-th pick by
`DIMINISH * ln(j)` so one long clip cannot fill the list. A `--labels FILE` (one `label` or `label | weight` per
line, or a `.json` list) replaces the default CLIP labels, weighted by how rare that label is in the clip, so a new
folder on a new topic needs no code change.

Fit and measured against the 87 moments picked by a person in `data/projects/pm-dayinthelife/moments.py` (29 of its
35 clips had a pick): `scripts/moments_eval.py FOLDER GT.json --cache DIR --models DIR --fit` splits clips by sorted
name (even positions tune, odd hold out), fits `COEF` by logistic regression on the tune half only, and reports
both halves plus an evenly-spaced baseline of the same count. Top 120: tune 32/48, hold-out 26/39, both halves
together 61/87 (even-spaced baseline 11). 70 minutes of footage: under 6 minutes, 2.4 GB peak, CPU only, originals
only read (`~/projects/automax/scripts/capped 4`). Re-run unchanged, with a `--labels` file of office/workday
labels instead of the defaults, on `data/projects/2026-12-03-dayinlife/broll/` (26 minutes, a different day): ran
in 2 minutes, no code change.

Known gap: a clip that is mostly a static video call (the PM meeting clip, `152456`) gives up only 2 of its 12
hand-gesture moments even with a wide quota — gestures that small and that slow barely move YuNet or the motion
signal. Good enough for cutting a reel's other footage; not a replacement for watching a long meeting clip by eye.

## The b-roll index

Every raw clip on Drive `content/` is described once. Look there before you open a video:

```bash
wonhee shots find "leaving office night"     # clips, best in/out seconds, privacy flag; --clear for no-question clips
wonhee shots scan                            # list Drive, fetch and measure what is new, make contact sheets
wonhee shots describe notes.json             # merge what you wrote from the sheets (a bad note changes nothing)
wonhee shots publish                         # INDEX.md, index.json, index.csv, thumbs/ into Drive content/broll/
```

The truth is `data/broll/index.json`; Drive holds a copy. It never moves, renames or deletes an original.

**The method: spend looking only where the picture changes.**

| tier | what | cost |
|---|---|---|
| 0 | List Drive with md5. Drop renders, exports and other people's reels by path (`NOT_BROLL`), collapse copies | one listing |
| 1 | Keyframes at 1 fps (all frames at 2 fps under 10 s), shrunk to 24x24 colour thumbs. A motion peak is a mean change over 12/255 and over 2.5x the clip's own median. Keep 4 / 6 / 9 / 14 frames for clips up to 8 / 30 / 120 / longer seconds: a third for the peaks, the rest the frames least like those kept, stopping when the next differs by under 9/255 | CPU |
| 2 | Read the contact sheets and write the notes | about 4 clips a sheet |
| 3 | Only for a clip you are about to use, or a logo or face you are unsure of: a dense strip (`fps=1` to `fps=3`) or one full-size frame | seconds a clip |

Measured on the first pass (2026-12-23): 186 clips, 2.7 hours of footage, 10,122 frames scanned, 997 kept to look at.

A note per clip, keyed by the first 8 characters shown on the sheet:

```json
{"c3e3fe79": {"summary": "Night walk on a wet sidewalk, red traffic lights.", "theme": "night and city",
  "tags": ["night", "walking", "rain"], "privacy": "clear", "privacy_note": "",
  "moments": [{"in": 22, "out": 41, "what": "red lights on wet pavement"}],
  "speed": "great", "sound": "", "use": "walk home"}}
```

- `privacy`: `clear`; `check` (blur, crop, or ask first; the note says what); `no` (never show, `find` hides it).
- Reuse the themes already in INDEX.md; a theme with one clip helps nobody.
- Limits: tier 2 sees about one frame in ten, so moment times are good to about a second and something short can be
  missed. Small logos hide at sheet size: run tier 3 on every shot that goes into an edit. Sound is not transcribed.
