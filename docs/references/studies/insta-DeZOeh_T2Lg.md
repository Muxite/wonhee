# Cosplay con (ref #2): the wake-up trend, white version

Reference `insta-DeZOeh_T2Lg`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/insta-DeZOeh_T2Lg/` (STUDY.md, ledger/, close/ sheets). Part of the [rejection loop insert mix](mix-rejection-loop-insert.md).

## Measured

- **Reel:** 552 frames at 60.0 fps, 1080x1920, 9.2 s; content fps [51.0, 55.6, 55.7, 60.0].
- **Shots:** 26 (median 0.067 s, mean 0.354 s); events by kind: cut 8, dip_white 6, dissolve_like 1, jump_cut 11, motion_shift 5, overlay 33, reused_clip 1, same_setup 1.
- **Sound:** 35 onsets, about 111.6 BPM (estimate).
- **Dips (measured):** f43-69 dip_white 10/6/11, peak 229.4, vignette 0.615; f98-124 dip_white 10/7/10, peak 229.6, vignette 0.616; f154-180 dip_white 10/6/11, peak 229.5, vignette 0.615; f211-237 dip_white 10/6/11, peak 229.2, vignette 0.615; f252-278 dip_white 10/6/11, peak 231.1, vignette 0.615; f422-449 dip_white 11/6/11, peak 231.1, vignette 0.615.
- **Reused footage (measured):** f91-99 repeats from f31 (same_setup, err 0.064); f123-163 repeats from f12 (reused_clip, err 0.022).
- **Jump cuts (ledger):** f325, f329, f331, f333, f335, f387, f389, f391, f455, f459.
- **Study:** US$0.2398 on `openrouter/google/gemini-4-carbon` at 10.0 fps (92 strip frames); events seen by both passes 12, model only 4, ledger only 47.

## How Wonhee reproduces it

- One sleep clip looped 3 times (`reused_clip`, err 0.022), one caption per loop.
- White dips between the loops, swapping the caption at the peak. At 30 fps: `cut beats` `"out": "white", "dip": [5, 3, 6]`,
  plus `"dip_vignette": 0.615`. A dark radial vignette also sits over all of the creator's footage: add
  `ffgrade: vignette=...` per shot, or use `dip_chain` `vignette: 0.615` over everything.
- Captions: white heavy sans with a thick black stroke at about 23% from the top (`caption_stroke` about 0.1 in `dip_chain`).
- Snap pose into the B&W letterboxed insert on the brass hit (f270-438, 5 internal shots). The insert is lifted with `crop` +
  `fit: width` + `bw`. No caption from the insert on.
- Footage needed: one sleep take, a wake take, a hands-up pose take, the payoff take, and the trend clip.

## Gemini vs the pixels

- Pro saw 5 of the 6 dips; it called the f422 dip a hard cut. Flash (2026-12-14 tier test) saw all 6.
- It named the man in the insert. The same man got a different name in another reel: do not trust or caption it.
