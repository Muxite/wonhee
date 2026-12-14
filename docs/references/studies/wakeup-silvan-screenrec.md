# The wake-up source reel (silvan): the AI-release version, black 6/1/6

Reference `wakeup-silvan-screenrec`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/wakeup-silvan-screenrec/` (STUDY.md, ledger/, close/ sheets). Part of the [rejection loop insert mix](mix-rejection-loop-insert.md).

## Measured

- **Reel:** 381 frames at 30.0 fps, 1080x1920, 12.7 s; content fps [27.8, 30.0].
- **Shots:** 6 (median 2.0 s, mean 2.117 s); events by kind: cut 1, dip_black 5, fast_motion 1, jump_cut 1, motion_shift 4, overlay 7, same_setup 3.
- **Sound:** 48 onsets, about 133.3 BPM (estimate).
- **Dips (measured):** f25-37 dip_black 6/1/6, peak 1.8, vignette 1.0; f52-64 dip_black 6/1/6, peak 2.6, vignette 1.0; f83-95 dip_black 6/1/6, peak 1.7, vignette 1.0; f130-142 dip_black 6/1/6, peak 1.9, vignette 1.0; f160-172 dip_black 6/1/6, peak 2.2, vignette 1.0.
- **Reused footage (measured):** f35-54 repeats from f5 (same_setup, err 0.046); f67-79 repeats from f37 (same_setup, err 0.016); f312-333 repeats from f282 (same_setup, err 0.035).
- **Jump cuts (ledger):** f120.
- **Study:** US$0.177 on `openrouter/google/gemini-4-carbon` at 10.0 fps (127 strip frames); events seen by both passes 7, model only 8, ledger only 8.

## How Wonhee reproduces it

- **The closest reference for Wonhee's wake-up reel.** `ref_audio.m4a` is its audio.
- He sleeps through 3 fictional AI releases, each caption swapped under a **black dip of exactly 6 / 1 / 6** on every
  1 s bar. All five dips are identical, linear and without a vignette, and only the video dips.
- "opus 5.5" wakes him into the hands-up pose during the music's pause.
- The insert lands on the drop at **4.6 s (f138)**: it fades up from black while a vertical motion blur decays over about
  9 frames. Then black 6/1/6 out, and the payoff: the laptop. At f228 the music hard-cuts to room tone.
- Wonhee: `cut beats` `"out": "black", "dip": [6, 1, 6]`; `"intro_blur": {"kind": "vertical", "frames": 9}` on the insert.
  Write-up: `data/projects/2026-12-13-wakeup-christmas/TREND_CLIP.md`.

## Gemini vs the pixels

- It named the man in the insert differently from three other reels. The identity is unreliable.
