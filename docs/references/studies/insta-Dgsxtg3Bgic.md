# Next generation of founders: jump-cut talking head with keyword photo pops

Reference `insta-Dgsxtg3Bgic`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/insta-Dgsxtg3Bgic/` (STUDY.md, ledger/, close/ sheets). Part of the [talking head pops mix](mix-talking-head-pops.md).

## Measured

- **Reel:** 930 frames at 30.0 fps, 1080x1920, 31.0 s; content fps [].
- **Shots:** 13 (median 2.533 s, mean 2.384 s); events by kind: jump_cut 12, motion_shift 1, overlay 16, same_setup 5.
- **Sound:** 205 onsets, about 91.6 BPM (estimate).
- **Reused footage (measured):** f373-380 repeats from f343 (same_setup, err 0.09); f748-755 repeats from f717 (same_setup, err 0.083); f769-776 repeats from f198 (same_setup, err 0.079); f781-788 repeats from f486 (same_setup, err 0.081); f871-879 repeats from f841 (same_setup, err 0.075).
- **Jump cuts (ledger):** f120, f154, f194, f278, f333, f393, f505, f599, f680, f756, f795, f880.
- **Study:** US$0.2089 on `openrouter/google/gemini-4-carbon` at 10.0 fps (310 strip frames); events seen by both passes 13, model only 9, ledger only 15.

## How Wonhee reproduces it

- Every breath pause jump-cut out (ledger: 12 jump cuts in 31 s), with no zooms and no B-roll.
- Two text layers: a static lowercase two-line title at 12% from the top, and one-word warm-yellow subtitles at chin
  height (46%), 2.5% cap height.
- 13 trios of photos pop onto the chest band. Measured from the frames: the first lands 2 frames before the word, the
  next ones 4 frames apart, each about 26% of the width at about 63% down, overlapping slightly, with no border or tilt.
  A trio clears in one frame on the next jump cut, or after about 1.2 s, or when the next trio replaces it.
- Wonhee: **`word_pops`** (built 2026-12-14 from this reel; validated against it: first pops 13/13 within 3 frames,
  clears a median 3 frames off). Also `takes` silence cuts, `speech_subs` + `compose_video` `captions` in `word` mode, and `sfx`.

## Gemini vs the pixels

- The Pro reply was cut off twice in round 1 (fixed: the budget doubles on a cut-off).
- Its "clears at" frames were wrong for several trios (one "clears" 1 frame after landing). The validation used the
  ledger's clears instead. Its landing frames were right to within 1-2 frames.
