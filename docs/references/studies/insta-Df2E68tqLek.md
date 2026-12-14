# Procrastimaxxing: black dips, insert broken by a self-insert and a photo stack

Reference `insta-Df2E68tqLek`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/insta-Df2E68tqLek/` (STUDY.md, ledger/, close/ sheets). Part of the [rejection loop insert mix](mix-rejection-loop-insert.md).

## Measured

- **Reel:** 668 frames at 60.0 fps, 1440x2560, 11.1 s; content fps [18.2, 22.0, 25.0, 26.7, 27.3, 27.7, 28.0, 29.2, 29.8].
- **Shots:** 27 (median 0.167 s, mean 0.412 s); events by kind: cut 13, dip_black 4, fast_motion 3, flash 1, jump_cut 11, motion_shift 4, overlay 2, same_setup 2.
- **Sound:** 58 onsets, about 144.6 BPM (estimate).
- **Dips (measured):** f38-66 dip_black 14/2/13, peak 0.0, vignette 1.0; f92-117 dip_black 12/2/12, peak 0.0, vignette 1.0; f222-249 dip_black 6/1/21, peak 0.2, vignette 1.0; f403-425 dip_black 13/8/2, peak 1.6, vignette 1.0.
- **Reused footage (measured):** f61-73 repeats from f1 (same_setup, err 0.104); f115-139 repeats from f8 (same_setup, err 0.052).
- **Jump cuts (ledger):** f282, f284, f286, f288, f338, f340, f342, f392, f394.
- **Study:** US$0.1643 on `openrouter/google/gemini-4-carbon` at 10.0 fps (112 strip frames); events seen by both passes 13, model only 7, ledger only 21.

## How Wonhee reproduces it

- One desk-collapse clip looped 3 times between **black** dips (60 fps: 12-14 / 2 / 12-13), each caption a fresh sigh.
- The insert is interrupted twice: a 0.35 s live self-insert on a crossed-arm pose (f270-288); then a photo-stack
  collage at 100 ms per photo (f456-612) with a background-removed self-profile laid over the model's (f504-516); then
  a flash cameo (f558-564) and the stack run in reverse (f570-618).
- Wonhee: `cut beats` shots with `print` (tilted white-border cards), `mask_cutout` for the cut-out self, and the
  reverse as shots listed backwards. A true stack, with older cards peeking out, is still a gap (insta gap 9).

## Gemini vs the pixels

- Not audited event by event. The dips, cuts and reuse are ledger-measured.
