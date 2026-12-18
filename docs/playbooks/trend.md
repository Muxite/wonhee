# Trend reels: pin first, three versions, then decide

`wonhee trend` exists because the wakeup-christmas trend reel took 21 versions (2026-12-13..18). The facts were
never pinned before cutting:

- the refs' timing relative to the drop was re-read by eye every round;
- the v13-v19 preview bed put the drop at 3.64 s instead of ~6.0 s, and nobody aligned the bed to the refs;
- a stock clip was trusted by its file name ("O'Pry snap.mp4" has no snap);
- Muk's taste notes were asked for one per round.

## Steps

1. **Pin** (about 1 min for six 8-12 s refs and six clips, CPU only):

   ```bash
   uv run wonhee trend pin <project> --ref <url-or-file> ... --clip <file> ... [--bed <audio>]
   ```

   This writes `<project>/pin/`:

   | File | What it holds |
   |---|---|
   | `timing.md` / `timing.json` | Per ref: the drop (the attack right after the pre-drop quiet gap, from `analyze/beats.py`'s gaps), the beat period (`analyze/beatgrid.py`) and the shot cuts (PySceneDetect). Every event is listed as `t - drop`. Audio is aligned by FFT cross-correlation, both to ref 1 and to the **anchor** (the ref that matches the others best), with the peak and the offset the drops imply. A ref whose peak to the anchor is under 0.3 is another recording of the sound; it is flagged and left out of the consensus. The consensus is the median drop time, reel length and beat (folded into 75-150 BPM), plus cut clusters (0.15 s), each with its support |
   | `sheets/refNN/` | A 5 fps contact sheet of every ref |
   | `clips/NN_<name>/` | A contact sheet of **every** input clip, with duration, fps, size and whether it has audio in `pin.json`. Look at it; never trust a file name |
   | `taste_questions.md` | The five questions for Muk, asked all at once and prefilled from the pin: hook (what is on screen at 0.0), payoff, captions (text, length), ending, and who films what |
   | `pin.json` | `status: pinned`, sha256 of every input plus a combined hash, the bed and its drop |

   URL refs are fetched with the study's yt-dlp fetch (`analyze/study.fetch`). The default bed is a ref with the shared
   recording that has enough lead-in to put its drop on the consensus.
2. **Ask Muk the five questions** in one message.
3. **v1**:

   ```bash
   uv run wonhee trend v1 <project>
   ```

   This writes `work/v1_beats.json` with one clip per segment of the consensus timeline. A cut always falls on the
   drop. When there are more segments than clips, the least-supported cuts are dropped first. The bed's `audio.in` is
   set so the drop lands where the refs put it. The spec is rendered by `cut beats` (no other renderer), and
   `taste_questions.md` is copied next to the output. Later versions are hand-edited specs rendered with
   `wonhee cut beats`.

## Gates (`reel.json` in the project)

`reel.json` is `{kind, versions, cap: 3, state, log}`. `pin` creates it with `kind: "trend"`.

- **No pin, no render.** `trend v1` refuses without `pin/pin.json`. `cut beats` refuses too when the project's
  `reel.json` says `kind: "trend"` and there is no pin. The escape hatch is `--no-pin "<why>"`, and the reason is
  logged. Projects without a `reel.json` render as before.
- **Three versions.** Every `cut beats` or `trend v1` render into a project with a `reel.json` adds a version. At v3
  the state becomes `decide`, the command prints `v3 = last version: ship as trial reel or drop; flag to Muk`, and
  `DECIDE.md` is written. v4 is refused unless you pass `--over-cap "<reason from Muk>"`, which is recorded.

## Measured on the wakeup-christmas examples (2026-12-18)

These are the six `* trndsttr.mp4` examples. bench is another recording of the sound (xcorr peak 0.07 against every
other ref): drop 5.60 s, flagged. The other five share one recording, with peaks of 0.95-0.98. Their drops are coffee
6.089, homies 5.797, im paying 5.936, paid internship 5.959 and sparring 6.056 s. Each xcorr offset agrees with the
offset its drop implies to within 2 ms. The consensus drop is 5.96 s and the beat 0.493 s (121.6 BPM, not the 130 BPM
of the old `hop on version` bed). The v1 render's drop measured 5.959 s. v19's preview measured 3.68 s, which is the
bug the pin exists to catch.
