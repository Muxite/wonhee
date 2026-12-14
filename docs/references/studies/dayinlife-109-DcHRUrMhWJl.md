# Day in the life, software engineer: no music, micro timestamps, UI gags

Reference `dayinlife-109-DcHRUrMhWJl`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/dayinlife-109-DcHRUrMhWJl/` (STUDY.md, ledger/, close/ sheets). Part of the [day in the life mix](mix-day-in-the-life.md).

## Measured

- **Reel:** 1483 frames at 30.0 fps, 720x1280, 49.4 s; content fps [30.0].
- **Shots:** 34 (median 1.3 s, mean 1.454 s); events by kind: cut 25, dissolve_like 6, fast_motion 10, jump_cut 8, motion_shift 15, overlay 4, same_setup 8.
- **Sound:** 229 onsets, about 131.9 BPM (estimate).
- **Reused footage (measured):** f442-449 repeats from f412 (same_setup, err 0.029); f469-483 repeats from f439 (same_setup, err 0.063); f600-607 repeats from f570 (same_setup, err 0.029); f831-842 repeats from f801 (same_setup, err 0.059); f873-886 repeats from f843 (same_setup, err 0.014); f917-933 repeats from f887 (same_setup, err 0.026); f969-984 repeats from f939 (same_setup, err 0.053); f1220-1228 repeats from f1190 (same_setup, err 0.055).
- **Jump cuts (ledger):** f230, f290, f401, f532, f570, f1125, f1272, f1334.
- **Study:** US$0.7936 on `openrouter/google/gemini-4-carbon` at 10.0 fps (495 strip frames); events seen by both passes 28, model only 5, ledger only 19.

## How Wonhee reproduces it

- Tiny two-line timestamp captions (`HH:MM` over a lowercase task), dead centre, about 2% cap height, one timestamp
  held across 2-4 cuts.
- No music: room foley plus dropped-in workplace sounds (a call chime, an error chord).
- A cursor clicks a retro button on the cut; a blur mask over the monitors.
- A 2 s teaser reused from late in the day under the title (ledger: 8 reuse runs).
- Wonhee: `compose_video` text layers or the `cut` HUD; `region_fx` for the monitor blur; `sfx`. Gap: there is no
  cursor-click sprite.

## Gemini vs the pixels

- Not audited event by event. The reuse runs are ledger-measured.
