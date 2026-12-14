# Larping in a foreign country: white 6/1/6 dips, insert as a callback

Reference `insta-DgsF31Si6V1`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/insta-DgsF31Si6V1/` (STUDY.md, ledger/, close/ sheets). Part of the [rejection loop insert mix](mix-rejection-loop-insert.md).

## Measured

- **Reel:** 317 frames at 30.0 fps, 1080x1920, 10.6 s; content fps [30.0].
- **Shots:** 11 (median 1.0 s, mean 0.961 s); events by kind: cut 5, dip_white 7, dissolve_like 2, fast_motion 1, motion_shift 7, overlay 1, reused_clip 1, same_setup 1.
- **Sound:** 41 onsets, about 100.8 BPM (estimate).
- **Dips (measured):** f22-33 dip_white 6/1/5, peak 249.5, vignette 1.0; f47-58 dip_white 6/1/5, peak 249.5, vignette 0.999; f111-123 dip_white 7/1/5, peak 253.0, vignette 1.0; f142-155 dip_white 7/1/6, peak 243.4, vignette 0.994; f180-192 dip_white 7/1/5, peak 250.0, vignette 1.0; f211-224 dip_white 6/1/7, peak 249.2, vignette 0.991; f253-275 dip_white 11/1/11, peak 250.8, vignette 1.001.
- **Reused footage (measured):** f59-76 repeats from f29 (same_setup, err 0.075); f194-216 repeats from f125 (reused_clip, err 0.007).
- **Study:** US$0.2127 on `openrouter/google/gemini-4-carbon` at 10.0 fps (106 strip frames); events seen by both passes 10, model only 11, ledger only 5.

## How Wonhee reproduces it

- White dips on every cut: 6-7 / 1 / 5-6, peak about 250, no vignette. Use `"out": "white", "dip": [6, 1, 6]`.
- The same 0.9 s insert dropped in twice, after each friend's reaction (list the insert shot twice).
- The payoff is a dark-to-bright contrast cut through a white dip (night transit to a yacht).

## Gemini vs the pixels

- Not audited event by event. The dips and reuse are ledger-measured.
