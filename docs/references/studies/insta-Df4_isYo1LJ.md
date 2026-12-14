# CS majors, 'it all worked out': beat-cut proof montage

Reference `insta-Df4_isYo1LJ`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/insta-Df4_isYo1LJ/` (STUDY.md, ledger/, close/ sheets). Part of the [montage mix](mix-montage.md).

## Measured

- **Reel:** 618 frames at 30.0 fps, 1080x1920, 20.6 s; content fps [25.4, 30.0].
- **Shots:** 31 (median 0.667 s, mean 0.665 s); events by kind: cut 30, dissolve_like 3, fast_motion 18, motion_shift 18, same_setup 1.
- **Sound:** 86 onsets, about 91.6 BPM (estimate).
- **Reused footage (measured):** f37-46 repeats from f7 (same_setup, err 0.031).
- **Jump cuts (ledger):** f514.
- **Study:** US$0.2948 on `openrouter/google/gemini-4-carbon` at 10.0 fps (206 strip frames); events seen by both passes 30, model only 3, ledger only 18.

## How Wonhee reproduces it

- A 1.6 s static intro, then 29 hard cuts on the beat (15-24 frames each, about 0.68 s).
- One 3-line stroked caption pinned at 18% from the top, on the top layer.
- A screenshot overlay slides up over 6 frames at 60% width, steps to 85% at f195 and to 100% at f204, across a background cut.
- Shot choice alternates effort with reward.
- Wonhee: `cut beats` with `beats` per shot and the same `caption` on every shot. The 3-stage receipt zoom needs
  keyframed overlays (insta gap 8, not built); today it is three timed `compose_video` layers.

## Gemini vs the pixels

- Not audited event by event. The cut list is ledger-measured (31 shots).
