# Day in my life, uni student (130 s): HUD timestamps and meme sounds

Reference `dayinlife-106-DdvUwdGNbal`, studied 2026-12-13 with `wonhee study` (two pass). Data, which is gitignored: `data/projects/2026-12-13-ref-study/studies/dayinlife-106-DdvUwdGNbal/` (STUDY.md, ledger/, close/ sheets). Part of the [day in the life mix](mix-day-in-the-life.md).

## Measured

- **Reel:** 3905 frames at 30.0 fps, 1080x1920, 130.2 s; content fps [27.5, 28.6, 29.1, 29.3, 30.0].
- **Shots:** 111 (median 1.167 s, mean 1.173 s); events by kind: cut 93, dissolve_like 12, fast_motion 92, jump_cut 17, motion_shift 89, overlay 9, reused_clip 1, same_setup 9, zoom_step 25.
- **Sound:** 542 onsets, about 151.9 BPM (estimate).
- **Reused footage (measured):** f224-246 repeats from f194 (same_setup, err 0.072); f368-379 repeats from f338 (same_setup, err 0.063); f380-387 repeats from f347 (same_setup, err 0.073); f478-485 repeats from f448 (same_setup, err 0.066); f1307-1318 repeats from f1277 (same_setup, err 0.07); f1659-1666 repeats from f1629 (same_setup, err 0.015); f2275-2317 repeats from f17 (reused_clip, err 0.089); f2849-2862 repeats from f2819 (same_setup, err 0.016); f3002-3012 repeats from f2972 (same_setup, err 0.018); f3774-3781 repeats from f3744 (same_setup, err 0.086).
- **Jump cuts (ledger):** f143, f171, f226, f289, f311, f508, f529, f899, f1277, f1629, f1984, f2011, f2607, f2781, f3256, f3395, f3744.
- **Study:** US$1.9947 on `openrouter/google/gemini-4-carbon` at 10.0 fps (1302 strip frames); events seen by both passes 36, model only 2, ledger only 201.

## How Wonhee reproduces it

- 79 cuts, about 1.6 s a shot, mixing tripod, walking selfie and first-person hand shots.
- A small two-line top-centre HUD at 14% (1.8% height): the timestamp on line 1, a comment with an emoji on line 2.
  Line 2 often updates 1-3 frames after the cut while the timestamp holds.
- Title card: "Day in my life", a subtitle that types on letter by letter (f3-72), then an "Ep. 3" pop.
- The opening 3.4 s returns at f2275 in its place in the day (ledger `reused_clip`): the in-media-res hook.
- No music and no voice. Room sound at 40-60%, plus about 50 meme sound effects and song hooks on actions and faces.
- Wonhee: the `cut` HUD layout, `compose_video` `type` for the title, the reuse as a repeated shot, `sfx` for
  synthesised hits. There is no meme-sound library: licensed clips come from Muk or Instagram's sound picker.

## Gemini vs the pixels

- It named the creator. Names are dropped here.
- The study cost US$1.99 on a US$1 cap: the cut-off retry was not priced. The cap now holds across the retry; use `--fps 5` past a minute.
