# Measured breakdown and golden compare (`wonhee breakdown`)

Status: approved (Muk, 2026-12-12: "reverse engineer [rea-video] but look at it critically… do the same for existing
wonhee and the problems with it, and then improve wonhee based on all findings"), built. DESIGN.md › Stage 5.

## Why

Wonhee's worst repeated failure is not rendering quality. It is shipping a draft that misses the golden in a way a
still contact sheet hides. On 2026-12-05 five codesweat reels (electron bench, OSI layer, leak budget, rust throttle,
texture dupes) passed review at 8/10 or more while their top half was a static dashboard. The golden check was a
6-frame sheet a model eyeballed, and a still sheet cannot show that nothing moves.

## What we took from rea-video, and what we left

[rea-video](https://github.com/JuneYaooo/rea-video) (Apache-2.0, ~18k stars, read at commit 79840bd, 2026-12-10)
reverse-engineers a video shot by shot: was each shot filmed, AI-generated or coded, and how to remake it. It writes a
layered breakdown in the open [VIDEO.md](https://github.com/videomd/videomd) format.

Taken (methodology, no code or dependency):
- **Measure first, keep measured apart from inferred.** In VIDEO.md a key ending in `~` is inferred. Our package
  has only measured keys.
- **Layered for agents.** A card of about 150 tokens, a map that gives each file's size and when to read it, one
  timeline line per shot, then a file per shot. An agent answers most questions from the card and the timeline.
- **Cut times with source frame numbers**, so a remake lines up to the frame.
- **Rhythm as one digit per half second.** A 14 s reel's motion fits in 28 characters.
- **Conformance to the open format**, so other tools can read our breakdowns (the spec's card, map, timeline and
  shot-file rules are asserted in `tests/test_breakdown.py`; the reference `videomd check` runs there when installed).

Left out, because Wonhee makes its own pictures and does not need to know how someone else's were made:
- production-method forensics (sensor noise, frame cadence, AIGC tags), VLM and agent fusion;
- stem separation (about 216 MB of ONNX models), OCR, speaker diarisation;
- remake planning for video-generation models (Wonhee never generates imagery: VISION › Never).

## Contract

`wonhee breakdown VIDEO [-o DIR] [--layout full|codesweat]` writes the package. With `--golden G`, it instead measures
both files and prints pass / warn / fail rows, and exits 1 on any fail. MCP `breakdown` does the same. Engine
`wonhee/analyze/breakdown.py`: CPU only, no model, no DB, about 2 s for a 14 s reel.

Measured per region (`codesweat` = G1's stack: top 1000 px, band 176 px, face; `full` = the whole frame), at 12 analysis
frames a second on a 108 px wide thumbnail:
- **active**: the share of steps where at least 0.15% of the region changed;
- **p90**: the 90th percentile of the changed share per step (how hard it moves when it moves);
- **spread**: the mean number of cells touched in a 6x6 grid (one widget, or the whole screen);
- **hook**: the largest changed share in the first 0.5 s;
- **curve**: one digit per 0.5 s (0 still, 9 means 30% or more changed).

Audio: integrated LUFS and true peak (ffmpeg `ebur128`), RMS per 0.5 s, silences of 1 s or more under -50 dBFS, and
sharp hits per second. A hit is a 5 ms frame of the first-differenced signal that is 6 dB over the median of the
100 ms before it.

## Calibration (development set, not held out)

Thresholds were set while looking at these files, so treat them as a development-set result.

| reel | top p90 | spread | first 0.5 s | compare |
|---|---|---|---|---|
| G1 ER (golden) | 0.136 | 17.3 | 0.062 | - |
| UML v1, electron v2, leak v3, rust v2, OSI v3 (operated) | 0.237-0.281 | 14.3-20.9 | 0.046-0.163 | motion pass (UML v1 warns: typing 6.4 hits/s vs 11.6) |
| electron v1, leak v1, rust v1, texture v1, OSI v1 (static dashboards) | 0.004-0.039 | 3.4-7.1 | 0.000-0.021 | fail on motion, spread and hook |

The gap is about 3.5x on p90 between the best miss and the weakest operated reel. The fail lines sit at 40% (p90),
60% (spread) and 50% (hook) of the golden.

## Limits

- It cannot judge scene fit (M0), legibility on a phone, or whether the joke lands. A pass is necessary, not
  sufficient; a person still watches the golden and then the draft.
- Change share also rises with noise or grain, so a fried look would score as "busy". Keep the eye check.
- The hit counter counts any sharp transient, not only keystrokes. Sync is not measured.

## Follow-ups (not built)

- Feed a reference post's timeline (cuts per minute, hook motion, loudness) into the `teardown` dossier, so
  teardowns can cite timings instead of guessing them. That needs a teardown version bump.
- File check (toolkit R3) can reuse `measure` for black runs, loudness and length.
