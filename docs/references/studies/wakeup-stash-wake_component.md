# Stash cut: couch wake into the insert (from silvan)

Reference `wakeup-stash-wake_component`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/wakeup-stash-wake_component/` (STUDY.md, ledger/, close/ sheets). Part of the [rejection loop insert mix](mix-rejection-loop-insert.md).

## Measured

- **Reel:** 162 frames at 30.0 fps, 1080x1920, 5.4 s; content fps [30.0].
- **Shots:** 5 (median 1.0 s, mean 1.08 s); events by kind: dip_black 3, fast_motion 1, jump_cut 1, motion_shift 4, overlay 2.
- **Sound:** 30 onsets, about 157.9 BPM (estimate).
- **Dips (measured):** f2-9 dip_black 1/1/6, peak 1.7, vignette 1.0; f44-56 dip_black 6/1/6, peak 1.9, vignette 1.0; f74-86 dip_black 6/1/6, peak 2.2, vignette 1.0.
- **Jump cuts (ledger):** f34.
- **Study:** US$0.1269 on `openrouter/google/gemini-4-carbon` at 10.0 fps (54 strip frames); events seen by both passes 4, model only 4, ledger only 3.

## How Wonhee reproduces it

- Own footage fades to black over 6 frames (f44-49), then 1 black frame.
- The insert runs f51-79: fade up plus the vertical smear clearing by about f60, a sharp hold, then 6 frames to black.
- The music returns exactly on f51 and the next hit lands on the payoff (f81).

## Gemini vs the pixels

- The same no-zoom check as bw_component.
