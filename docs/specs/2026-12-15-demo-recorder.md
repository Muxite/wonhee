# Site demo recorder (`wonhee demo`)

Status: built 2026-12-15. Asked for by Muk for Forge hackathon demos: "human-esque simulated animations where it
looks like a real human could be navigating and looking around and typing ... in a very nice nearly animated way
but when using a real local site", with framedrops and slowdowns hidden.

## Contract

1. **Real site, animated look.** Steps run against the live page (real hover, focus, clicks, network). What the
   viewer sees is composed: a drawn cursor, click ripples, a cropped camera. Nothing in the page is faked.
2. **Virtual time.** Frame N is captured at video time N/fps. Page JS timers (Playwright clock) and CSS
   animations/transitions (Web Animations, paused, `currentTime` set per frame) follow video time only. Network and
   rendering are waited for in real time *between* frames (`take.stalls` lists each hidden wait). Consequence: a
   1.5 s API call costs 0 s of video unless the script asks to show it; a slow or busy machine makes rendering slower,
   never the video jerkier.
3. **Motion modules** (each has a requirement list; suites in `tests/demo_reqs/`):
   - `ease.py`: easing curves (easings.net set, CSS `cubic-bezier`, back, damped spring), keyframe `Track`.
   - `cursor.py`: Fitts-law duration, one-bend curved path, minimum-jerk speed profile, overshoot-and-settle on long
     moves, no speed jumps (≤ 8% of peak per 1/240 s), seeded.
   - `keystrokes.py`: typing plan with word/sentence pauses, lognormal rhythm, QWERTY-neighbour typos noticed after
     0-3 characters and fixed with Backspace; the final text is always exact.
   - `camera.py`: focus list -> eased pan/zoom keyframes; leads each action, holds through it, deadzone (no twitch
     on nearby targets), speed caps, never leaves the page.
4. **Camera sees consequences.** Besides click/type/look targets, `compose.reveal_focuses` diffs the frame at each
   click against ~1 s later and frames the changed area (results, a toast, a dialog). The take ends wide.
5. **Motion gate.** `demo check` on the encoded video: freezes (a held frame inside motion), jumps (a step several
   times its neighbours, by pixel change or by global shift), stutter share (short 1-5 frame holds between changes:
   the screencast signature) and camera jerk. A render that fails it is not done. Stills are never the check.

## Script

See the `record.py` docstring. Camera options go under `camera:` in the script or `--camera` JSON on
`compose`; `reveal: false` and `end_wide: 0` turn the two automatic focuses off.

## Measured (2026-12-15, jifan, fixture site `tests/fixtures/demo_site/`)

| | wonhee demo | Real-time screencast (CDP, same flow) |
|---|---|---|
| frames the browser delivered for 10.5 s | 631 of 631 | 164 of 630 |
| stutter share (`demo check`) | 0.038 (ok) | 0.223 (stutter) |
| 1.5 s slow search API | hidden (0 s on screen, 1.5 s real wait between frames) | shown as 1.5 s of "Searching…" |
| render time for 10.5 s at 60 fps, 2x capture | ~85 s record + ~60 s compose | real time |

## Who built what

The four motion modules were given to the local intern (Qwen on Strata via Hermes) as work packages with
held-out tests; see automax `services/intern/results/2026-12-15-packages.md` for times, transcripts and outcomes,
and the module docstrings for which version shipped.
