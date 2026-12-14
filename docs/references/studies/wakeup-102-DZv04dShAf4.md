# Snap-to-remember meme cutaway (not the wake-up trend)

Reference `wakeup-102-DZv04dShAf4`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/wakeup-102-DZv04dShAf4/` (STUDY.md, ledger/, close/ sheets).

## Measured

- **Reel:** 253 frames at 30.0 fps, 720x1280, 8.4 s; content fps [].
- **Shots:** 3 (median 2.467 s, mean 2.811 s); events by kind: dip_black 2, overlay 6, same_setup 4.
- **Sound:** 40 onsets, about 142.0 BPM (estimate).
- **Dips (measured):** f61-87 dip_black 13/2/12, peak 5.4, vignette 1.0; f136-161 dip_black 12/2/12, peak 5.4, vignette 1.0.
- **Reused footage (measured):** f35-46 repeats from f5 (same_setup, err 0.043); f114-127 repeats from f84 (same_setup, err 0.042); f128-135 repeats from f88 (same_setup, err 0.042); f230-237 repeats from f200 (same_setup, err 0.083).
- **Study:** US$0.1274 on `openrouter/google/gemini-4-carbon` at 10.0 fps (85 strip frames); events seen by both passes 2, model only 4, ledger only 6.

## How Wonhee reproduces it

- A pose-matched meme cutaway: he copies the "snapping, trying to remember" meme, and the original is cut in
  letterboxed (22-78% of the height).
- Slow **black dips 13 / 2 / 12** at 30 fps (about 0.9 s each) under one static caption.
- Wonhee: `cut beats` `"out": "black", "dip": [13, 2, 12]`; the meme shot with `crop` + `fit: width`.

## Gemini vs the pixels

- Right where the saved note was wrong: it said this is not the wake-up trend.
