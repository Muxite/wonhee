# Plan: edit real footage well (the dayinlife toolkit)

Status: approved by Muk's ask, 2026-12-13 ("a lot of wonhee's development effort needs to go into the ability to edit
and edit well … think of it as we are upgrading reality into a perfect edit"). Phase 1 is built; the later phases are
`proposed` until each one is started.

## Why this, and why now

Muk expects much of the coming work to have the shape of the dayinlife reel: a lot of raw phone footage from a real
day, cut into a short, clean, captioned reel. dayinlife took the most effort of any piece and came out good, so it is
the model. This plan reads where that effort went and turns the parts that will recur into a toolkit (AGENTS.md,
"When to make a node": a topic with several reels gets a toolkit; lossless or not at all).

## Where the dayinlife effort went (measured from `data/projects/2026-12-03-dayinlife/`)

16 versions in 5 days (v1 to v14, with v7 as four variants and v13b). 67 source clips, 8.4 GB, two shoot days cut as one.

| Effort | What happened | What it cost |
|---|---|---|
| The renderer | The same ~400-line `render.py` was copied into v7 (4 times), v8, v9, v10, v11, v12, v13 and v14, each with a small change (gamma in v13, styles in v9). | 11 copies, all in gitignored `data/`, none reusable by another reel |
| Lines (subtitles) | Most versions after v9 were Muk correcting the lines: facts about his job, no failure talk, no hype words, his own phrasing kept. | 6 rounds with Muk |
| Pacing | `check_read.py` (read time = 0.6 s + words / 3.2 after the type-on) and `fit_cards.py` (fit footage to the words). Muk's v13 rule: play the whole clip sped up rather than a 1x slice. Length went 95 s → 72 s → 50 s → 35 s at his asks. | 4 rounds |
| Selection | Gemini catalog of 62 clips against a beat sheet ($0.86), a v7 matrix of 4 cuts ($1.80), contact strips per clip. | most of the paid spend |
| Grade | Per-clip looks (v4 to v12), then ONE look plus per-shot exposure match by gamma (v13). Muk: "no grain". | luma measured by hand, no script kept |
| Privacy | `screens.py`: blur screens, keep a joke line sharp in a window tracked by template matching. | copied 8 times |
| Captions on screen | Time types first, then the line; white with a soft shadow, a soft box only on busy or bright backgrounds (chosen by eye). | 5 style tests |
| Sound | Ambient on 1x shots, silence on sped-up shots, soft key clicks under each type-on (`audio_post.py`, depends on a file in gitignored `data/lastday-project`). | 3 tunings |
| Review | Gemini persona reviews (6/10 every round), each claim checked on frames; question cards to Muk. | 2 rounds a version max |
| Drive | `drive_safe.py` (now in `scripts/`): read-only footage, new `outputs/vN/` per version. Pulls are depth 1, so a nested folder of more footage is silently skipped. | none, but nested folders are missed |

The lesson: the cut itself is bespoke (which clips, which lines, what order), but the machinery under it was rebuilt
every version. That machinery is what Wonhee should own.

## The toolbox Muk asked for, mapped

| Ask | Today | Plan |
|---|---|---|
| Pick the right clips out of far more footage | Gemini catalog script, SigLIP `shots` search, contact strips | **P1** `cut scan`: one measured table for a whole footage tree (nested folders included): duration, real start time, rotation, fps, exposure, sharpness, motion, shake, dead spans. **P2** `cut log`: a cheap vision log per clip against the beat sheet (the dayinlife catalog prompt, promoted), cached per clip |
| Know what to cut, and how to pace | `check_read.py`, `fit_cards.py` | **P1** `cut pace`: the read-time gate and the fit (whole clip sped up, Muk's v13 rule) as one tool |
| Editorial subtitles (not verbatim) | Muk's lines, rewritten by hand each round | **P2** a facts file per reel plus a line lint (≤ 14 words, no hype words, a fact must be in the facts file). The model drafts, Muk decides; facts about his work are never invented |
| Engaging subtitle display, and subtitle management for comprehension (Muk, 2026-12-13, reference content 123) | Typed time-then-line, shadow, box by eye | **P1** in the engine, plus the corner (`hud`) layout: fixed brand line, time and 1-3 word label in a fixed spot, so shots can cut under a label that stays put. **P2** word-timed big subtitles behind the speaker for talking clips (only the words that carry the line), labels spanning several cards, auto box where the background is busy. Lessons: [production/footage.md › Subtitle management](../production/footage.md#subtitle-management-lessons-from-a-reference-content-123-2026-12-13) |
| Rotoscoping and effects | `chroma_key`, `mask_cutout`, `text_behind`, `region_fx` engines exist; none has run on a real reel | **P3** text behind the subject on a real clip, checked in motion. Only if it is lossless against a hand-made version (node rule) |
| Clean look, curves, grading | Filter LUT + texture + gamma | **P1** one look per reel, LUT built in-process, and `cut match`: per-shot exposure match measured, not guessed. **P2** white-balance match across shoot days |
| Make low-quality footage look better | `nlmeans`, `hqdn3d`, `deband`, `unsharp` per segment | **P1** the same ladder as named `enh` steps in the engine. **P3** upscale (Real-ESRGAN on the GPU) and smooth slow motion, measured against the plain ladder before it is used |
| Review the edit with Muk | `breakdown --golden` compare.mp4, Gemini persona review | **P1** every render writes a contact sheet and a 540p preview. **P2** a review pack: the beat list (time, line, clip, speed, seconds) beside the preview, sent as one message with at most two questions |
| Find or request components (Muk, 2026-12-13: "the ability to search or request (another agent like muse) to find components is also critical … say 'if you could add this 1 clip with this framing it would be very valuable to your goal'") | `shots search`; the Muse bridge (wonhee-lead only) | **P1** `cut needs`: each beat's wanted components are searched in the indexed footage; the rest become shot requests for Muk (what, framing, seconds, why) and questions for the Muse. **P2** search the grabbed reference library and archive sources too |
| Use the Drive folder well | `drive_safe.py`, depth 1 | **P1** nested content folders are scanned and pulled (outputs excluded at any depth); a clip's folder path is part of its record. Outputs stay shallow: `<reel>/outputs/vN/` and nothing deeper |

## Phase 1 (built in this change)

`wonhee cut` is the toolkit, and `wonhee/edit/cut.py` is its engine. The engine is the v14 renderer, promoted with
no change to what it draws.

- `wonhee cut render EDIT.json --footage DIR [--work DIR] [--out DIR] [--only N…]`: one ffmpeg pass per card
  (seek, rotate, speed, 9:16 crop, exposure, `enh` steps, one look as a LUT plus texture, the typed time-and-line
  overlay, ambient or silence), joined with hard cuts, plus a 540p preview and a contact sheet. Unchanged cards
  are reused from the work folder.
- `wonhee cut audio EDIT.json IN.mp4 OUT.mp4 [--clicks DB]`: soft rounded key clicks under each card's type-on,
  the near-silent-cut mix (no loudness normalisation, which makes every type-on a hit).
- `wonhee cut pace EDIT.json [--fit] [--slack S]`: every card is checked against its read time; `--fit` speeds the
  whole shot up to the target instead of trimming it.
- `wonhee cut match EDIT.json --footage DIR [--target 105]`: measures each shot's mean luma and writes the gamma that
  brings it to the target (clamped 0.85 to 1.4), so the grade starts from matched exposure.
- `wonhee cut scan DIR [-o footage.json]`: the measured table for a footage tree, nested folders included,
  `outputs/` skipped at any depth.
- `wonhee cut needs EDIT.json [--search]`: covered components with candidates, shot requests for Muk, questions
  for the Muse.
- `scripts/drive_safe.py pull … --all`: pulls nested folders too (outputs excluded at any depth).

**Lossless proof:** the v14 edit, rendered by the engine, is compared with the delivered v14 in motion
(`wonhee breakdown engine.mp4 --golden outputs/v14/dayinlife_v14.mp4`) and by PSNR per frame. The result is in the
commit and in `docs/production/footage.md`.

## Later phases (proposed)

- **P2** `cut log` (vision log per clip against a beat sheet, cached, cost-capped under $1 a reel), the line lint with
  a facts file, the auto text box, white-balance match across days, the review pack.
- **P3** text behind the subject on real footage, upscaling and slow motion, each measured against the plain version
  and kept only if it wins in motion.
- **Nodes:** `cut render` becomes a node once a second reel uses it, with the footage as stored media, so its runs show
  in `wonhee node usage`.

## Result: lossless (measured 2026-12-13)

The v14 edit (`data/projects/2026-12-03-dayinlife/work/v14/edit.json`, the cut Muk posted) rendered through
`wonhee cut render` is **byte-identical** to the delivered `outputs/v14/dayinlife_v14.mp4` (same md5; PSNR inf, SSIM
1.000), and `breakdown --golden` gives identical curves on every row. `cut audio` gives the same decoded audio track as
the delivered `_clicks.mp4`; that file's picture was re-encoded afterwards for size (26 MB), which is a delivery step
the toolkit does not do yet. Render time: 398 s for 16 cards on jifan.
