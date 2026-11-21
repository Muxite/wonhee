# Video review: have a vision model watch footage and help pick the best

Why this exists: we shoot several takes of the same kind of thing (walking, desk, screen wall) and need to pick the best one per
subject with reasons, not vibes. A vision model can watch every take for cents. It is a good describer and a mediocre judge, so
this method makes it describe first, score with evidence second, and compare last, and it never lets the model be the only
witness for anything that can be measured.

Status: **proposed, untested.** The model choices and cost numbers below are estimates; section 8 (calibration) is how we
replace them with measured ones. No audio is used anywhere: strip it before sending.

## 1. What to trust it for
| Trust | Do not trust |
|---|---|
| What is in frame, what moves, camera steadiness, light, whether text or faces are covered, why one take reads better | Timestamps (they drift between runs and scenes get invented, see [TOOLS](../TOOLS.md)), exact counts, anything about sound |
| Relative judgement between two clips shown together | An absolute score on one clip (inflated, clusters at 4/5) |

So: times come from ffmpeg, rankings come from comparisons, and every score carries a quote of what the model says it saw.

## 2. Prepare the clips (once per clip)
1. `ffmpeg -i in.mp4 -an -vf scale=-2:540 -r 12 -c:v libx264 -crf 28 review/<subject>/<id>.mp4`. No audio. 540 px tall, not the 360 px
   used for logging, because gait, shake and framing need detail. Keep portrait as shot.
2. Measure facts the model must not guess, into `<id>.facts.json`: duration, scene cuts (`select='gt(scene,0.25)'`), a shake score
   (mean optical-flow magnitude of the whole frame, or frame-diff on a 1 fps strip), mean brightness, and first-vs-last frame
   similarity (loop quality). Pass these to the model as text so it reasons from them.
3. One folder per **subject** (walking, desk, wall-screen, ...). A subject is a kind of shot we would use for the same job, so
   comparing inside it is fair. Put every take there; do not compare across subjects.

## 3. Pass A: log (per clip, cheap model, objective only)
Model: `google/gemini-3.5-flash-lite` (the existing `viewer` preset, about $0.005 a clip by the earlier measurement). Temperature
0.1, JSON only. Questions, no opinions:
- `subject` (what the shot is), `setting`, `what_is_in_frame`, `person` (visible, from behind, face, third parties: yes/no),
- `camera` (tripod / handheld / walking; shake 0-5), `framing` (where the subject sits, headroom, cropped limbs),
- `light` (bright / dim / mixed, blown or crushed areas), `text_or_ui_in_frame`, `first_second` (what happens in the first 1 s),
- `motion_beats` (what changes and roughly when, as a rough order, not times), `problems` (blur, other people, brands, glare).

## 4. Pass B: score with a rubric (per clip, stronger model)
Model: `google/gemini-3.8-flash` (proposed; $0.75 / $3.75 per M tokens). Each criterion is 0-5 **and** one sentence of evidence
("the lamp flares at the start"); a score with no evidence is discarded. Criteria for reel footage (we favour simple, see
[simple wins](../../data/posts/2026-11-19-gta6-larp/README.md)):
| criterion | what 5 means |
|---|---|
| hook | the first second already shows the subject doing the thing |
| subject clarity | one obvious subject, nothing competing |
| stability | locked or smoothly moving; walking footage allows a steady gait, not jolts |
| framing | subject placed with room for the caption zone (top ~50% free for text reels) |
| light and colour | readable, not blown, not muddy |
| cleanliness | no third-party faces, brands, UI, hearts or text we did not add |
| motion interest | something changes through the whole clip, no dead stretch |
| loop | last frame matches the first (use the measured similarity as a hint) |
| fit | matches the caption or idea given in the prompt |
Weights are per purpose and live in the run file, not the model. Default: hook 2, stability 2, clarity 2, cleanliness 2, the rest 1.

## 5. Pass C: head-to-head inside each subject (the part that picks winners)
Take the top 4-5 from pass B. Show the model two clips at once (two `video_url` parts, labelled A and B), ask "which would stop the
scroll and which is cleaner to reuse, and why", then run it **again with A and B swapped** (position bias is real). A pair counts
only if both orders agree; disagreements are ties. Rank by wins. Use a different model family for a second vote on the final
top 3 (proposed: `qwen/qwen3.8-omni-flash`, or `google/gemini-3.1-pro-preview` as a tiebreak) so one model's taste is not the whole answer.

## 6. Ground the result
- Cut points and in/out times come from the ffmpeg facts and a contact sheet, never from the model.
- A human (the owner) looks at the top 3 per subject. The model proposes, the owner picks.
- Spot-check any claim that would change the pick (e.g. "text is legible", "face visible") on stills at the claimed moment.

**Seen in the first run (2026-11-19):** the measured "hard cut" threshold (frame diff > 28) fires on a fast whip-pan, and the scoring model then
repeated it as a "mid-clip cut". Before trusting a cut count, look at the contact sheet: the best walking take was one continuous shot.

## 7. Outputs (per project, under `review/`)
- `<subject>/<id>.log.json`, `<id>.score.json`, `<id>.facts.json` (raw answers kept, like `gemini/` in `larp-drive`),
- `<subject>/ranking.md`: top 3 with why, the risks, suggested in/out points (ffmpeg-verified), and the head-to-head table,
- one line per run: models, prompt version, date, cost, so results are comparable later.

## 8. Calibrate before trusting it
Use the owner's own picks as the anchor. Current prior: **of the walking takes, the last two are better.**
1. Run the whole method on the walking set. Do the last two rank top 2? Report the agreement as a number (hits out of picks), not a feeling.
2. If not, read the model's evidence for why. If it is right about something real (a jolt, a flare), tell the owner; if it is wrong,
   change the rubric wording or weights once and re-run. Do not keep tuning until it matches, that only teaches it our guess.
3. Repeat each clip 3 times: a criterion whose score moves more than 1 point between runs is dropped.
4. Swap in the second model family: agreement between the two is the confidence, disagreement means a human decides.
5. Record cost per clip and per subject; replace the estimates below.

## 9. Cost (first run, measured 2026-11-19; the estimate below it was too high)
Log about $0.0015 a clip, score about $0.006 a clip, head-to-head about $0.003-0.005 a call (50 calls for a 6-take and a 5-take subject). Whole first run about $0.5.

### Original estimate (not measured)
Log about $0.005 a clip (measured earlier at 360 px, 540 px will cost more); score and head-to-head a few cents a clip. A subject of
10 takes is roughly $0.30-0.60 for the whole method; a project of 30 takes about $1-2. Verify on the first run.

## 10. Where moeka fits
moeka has only an OpenRouter key, so the calls go through OpenRouter either way (`/home/muk/projects/moeka/keys.env`). Do not use moeka's
`view_media`: it samples 8 stills, so it cannot judge motion, pacing or gait. Use the `viewer` preset's model, or the pass models above,
with a `video_url` data URL.
