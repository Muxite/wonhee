# Codesweat G1: ER-diagram speedrun (Muk's own reel)

Reference `codesweat-G1-er-diagram`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/codesweat-G1-er-diagram/` (STUDY.md, ledger/, close/ sheets).

## Measured

- **Reel:** 420 frames at 30.0 fps, 1080x1920, 14.0 s; content fps [30.0].
- **Shots:** 4 (median 3.083 s, mean 3.5 s); events by kind: jump_cut 3, motion_shift 4, reused_clip 1.
- **Sound:** 162 onsets, about None BPM (estimate).
- **Reused footage (measured):** f30-37 repeats from f0 (reused_clip, err 0.068).
- **Jump cuts (ledger):** f165, f278, f350.
- **Study:** US$0.108 on `openrouter/google/gemini-4-carbon` at 10.0 fps (140 strip frames); events seen by both passes 0, model only 14, ledger only 4.

## How Wonhee reproduces it

- A split screen: the screen recording on top (about 885 px), the face cam below (about 845 px), a 190 px black spacer.
- A timelapse of about 80-100x until 13.0 s, then 1x for the zoom-out.
- Clipped, distorted keyboard sound. No captions: the joke is in the schema names.
- Wonhee: the codesweat skill and worksim scenes (`.claude/skills/codesweat`); `cut beats` `crop` + `fit: width` +
  `box_y`, or `compose_video` with two video layers; `speed`.

## Gemini vs the pixels

- Nothing contradicted. The ledger found only 2 jump cuts: there are no transitions to copy.
