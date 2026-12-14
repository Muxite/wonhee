# Day in the life, trade assistant: 4-beat shots and sticker slides

Reference `dayinlife-111-Dck6j8puh5B`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/dayinlife-111-Dck6j8puh5B/` (STUDY.md, ledger/, close/ sheets). Part of the [day in the life mix](mix-day-in-the-life.md).

## Measured

- **Reel:** 1163 frames at 30.0 fps, 720x1280, 38.8 s; content fps [30.0].
- **Shots:** 23 (median 1.733 s, mean 1.685 s); events by kind: cut 21, dip_black 1, dissolve_like 7, fast_motion 25, motion_shift 20, overlay 1, same_setup 1, zoom_step 5.
- **Sound:** 274 onsets, about 161.1 BPM (estimate).
- **Dips (measured):** f1139-1140 dip_black 1/1/0, peak 12.4, vignette 1.0.
- **Reused footage (measured):** f390-412 repeats from f360 (same_setup, err 0.086).
- **Jump cuts (ledger):** f845.
- **Study:** US$0.2753 on `openrouter/google/gemini-4-carbon` at 10.0 fps (388 strip frames); events seen by both passes 20, model only 1, ledger only 33.

## How Wonhee reproduces it

- 1.7-2.2 s shots (4 beats of the sped-up track); a spin cut and a jump cut for outfit changes.
- Small two-line timestamp captions dead centre (about 2.5% height).
- Sticker collages on black (stock photos plus an iOS cut-out of herself) where filming was not allowed.
- A phone drop to black at the end (a 1-frame dip, measured).
- Wonhee: `cut beats` with `beats: 4`; `mask_cutout` + `compose` for the sticker slides.

## Gemini vs the pixels

- Not audited event by event.
