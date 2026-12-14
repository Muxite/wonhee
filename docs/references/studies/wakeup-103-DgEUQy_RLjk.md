# Claude promo on the wake-up trend: 4 loops and a teaser flash

Reference `wakeup-103-DgEUQy_RLjk`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/wakeup-103-DgEUQy_RLjk/` (STUDY.md, ledger/, close/ sheets). Part of the [rejection loop insert mix](mix-rejection-loop-insert.md).

## Measured

- **Reel:** 263 frames at 30.0 fps, 720x1280, 8.8 s; content fps [30.0].
- **Shots:** 14 (median 0.75 s, mean 0.626 s); events by kind: cut 6, dip_black 2, dip_white 6, dissolve_like 6, fast_motion 6, flash 1, motion_shift 13, overlay 2, reused_clip 1, same_setup 1.
- **Sound:** 26 onsets, about 103.4 BPM (estimate).
- **Dips (measured):** f20-33 dip_white 7/1/6, peak 248.2, vignette 1.052; f47-59 dip_white 6/1/6, peak 245.4, vignette 1.05; f74-86 dip_white 6/1/6, peak 228.2, vignette 1.041; f103-115 dip_white 3/1/9, peak 229.5, vignette 1.046; f121-128 dip_white 3/1/4, peak 228.0, vignette 0.994; f154-162 dip_white 5/1/3, peak 243.7, vignette 0.974; f165-174 dip_black 8/2/0, peak 4.2, vignette 1.0; f250-262 dip_black 12/1/0, peak 6.5, vignette 1.0.
- **Reused footage (measured):** f83-92 repeats from f30 (reused_clip, err 0.046); f94-101 repeats from f40 (same_setup, err 0.067).
- **Study:** US$0.1234 on `openrouter/google/gemini-4-carbon` at 10.0 fps (88 strip frames); events seen by both passes 11, model only 9, ledger only 13.

## How Wonhee reproduces it

- A desk-sleep clip looped 4 times under quoted cliches, with white dips 6-7 / 1 / 6.
- **A 0.5 s teaser flash of the insert (f108-123) before the wake**, then the wake, then a 5-shot letterboxed montage
  on the drop (black 8 / 2 / 0 into it).
- The payoff caption drops its quotation marks to turn from mocked voices into a statement.
- Wonhee: `cut beats` `"out": "white", "dip": [6, 1, 6]`; a short insert shot before the wake shot.

## Gemini vs the pixels

- It called the song "Lights" while quoting the Trndsttr lyric. The title is wrong.
