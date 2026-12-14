# What I collect: result-first hook, accelerating ASMR montage

Reference `insta-DfXMmIRyrDc`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/insta-DfXMmIRyrDc/` (STUDY.md, ledger/, close/ sheets). Part of the [montage mix](mix-montage.md).

## Measured

- **Reel:** 1502 frames at 30.0 fps, 1080x1920, 50.1 s; content fps [30.0].
- **Shots:** 52 (median 0.75 s, mean 0.963 s); events by kind: cut 45, dissolve_like 4, fast_motion 17, jump_cut 6, motion_shift 47, same_setup 1, zoom_step 1.
- **Sound:** 293 onsets, about 155.8 BPM (estimate).
- **Reused footage (measured):** f30-51 repeats from f0 (same_setup, err 0.056).
- **Jump cuts (ledger):** f546, f703, f1186, f1389.
- **Study:** US$0.6664 on `openrouter/google/gemini-4-carbon` at 10.0 fps (501 strip frames); events seen by both passes 32, model only 5, ledger only 37.

## How Wonhee reproduces it

- Opens on the finished board (f0-117), then resets to blank.
- Mixed type in the intro: a serif type-on, a small sans, then a big bold title with hand-drawn stickers.
- Small cyan subtitles with a thin stroke at 62-65% down, only while she speaks.
- An accelerating montage: cuts of 0.4-0.9 s shrink to 6-frame snaps, then a hold on the reveal. Diegetic snaps stay loud.
- Wonhee: `speech_subs` + `burn_subtitles`; `compose_video` for the title and stickers. The pace curve (insta gap 10) is
  not built: give `dur` per shot in `cut beats` by hand.

## Gemini vs the pixels

- Not audited event by event.
