# Playbook: POV work-sim reels ("me below typing furiously, something happening above")

The format of Wonhee's best POV piece, the **ER-diagram reel** (posted 2026-11-30, caption typed in IG:
"POV: designing database for app with 5 users (1 dev account)"). Every later reel in this family fell short of it
(the UML-caption follow-ups of 2026-12-05). This page says why, and how to match it. Read it before any POV / larp /
"me working on X" reel. Golden file and frames: [GOLDEN.md](../taste/GOLDEN.md) › G1.

> Muk, 2026-12-06: "er diagram and uml all have the same format, me below typing furiously, something happening above"
> Muk, 2026-12-06: "how to handle zooming and panning so it looks just like a real editor takes work. all tasks for
> this POV thing have failed to live up to the original ER diagram that i published."

## 1. What the joke needs (the must-haves)

The joke is the contrast: absurd overengineering, done with total sincerity, for a ridiculous payoff in the caption.
The picture must sell **"a real person is doing real, hard work right now"**. That illusion is the format. Its parts:

| # | Must-have | Why | How the ER reel does it |
|---|---|---|---|
| M1 | **Operated software, not motion graphics.** A cursor moves, clicks, drags; text is typed letter by letter into a real-looking app | bars filling and boxes appearing on their own read as an animation, not as work | `wonhee worksim`: scripted cursor with overshoot-and-correct, press squish, drag ghost, double-click to edit, typed text with caret |
| M2 | **A camera that behaves like a person in an editor**: pans to where the next thing goes, zooms in to type, zooms out to wire, ends on a big zoom-out of the whole sprawl | a fixed canvas looks like a render; real people pan and zoom constantly | `camera: "auto"`, eased log-space zoom, `focus()` per action, the grid scales and moves with the camera, zoom % in the toolbar updates |
| M3 | **Real app chrome**: menu bar, file name, "Unsaved changes" → "All changes saved" on Ctrl+S, shape palette, search box, shortcut pills (Enter, Tab, Ctrl+S) | chrome is what makes the brain say "draw.io", not "video" | painted over the canvas every frame, so shapes run off the edges and clip like the real app |
| M4 | **Dense but plausible content**: realistic names and fields, a coherent layout (every table next to what it links to), built non-linearly (tables and links interleaved, starting from a few existing tables) | Muk: "make the ids somewhat realistic but the application genuinely absurd in scope"; "reorg the erd to be more coherent"; "mix in drawing tables and drawing relations" | `pre` tables at t=0; `order` interleaves drop/fill/edge domain by domain; `gen_chen_coherent.py` lays out on a grid |
| M5 | **Speed hides imperfections**: build sped ~24-31x, the reveal near real time | sped-up work reads as intense; jitter disappears | sim ~330 s → 14 s; `--tail 1.8` gives the zoom-out 1.8 s of video |
| M6 | **Face below, sped up, looking like intensive work** | "speed up my webcam a lot and make it look like I'm doing intensive work" | lastday webcam take at 4.45x, cropped to hide the sweater logo |
| M7 | **Loud keyboard, synced, throughout**: Muk's real typing, cut into hits and locked to each keystroke and click, plus a continuous typing bed | "add loud ass audio in line with clicks and keyboard usage"; "make it louder and increase the keyboard sounds throughout it" | `--keys` (cuts hits from `typing_raw.wav`), bed `lastday_v3_typing.wav` from 4 s at -5 dB, mastered to about -9 LUFS / -1 dBTP |
| M8 | **Caption native, in a band between diagram and face**, premise readable by ~2 s | caption on top covered the content; "we should put the caption in the middle" | clean file has no text; Muk types it in IG (Classic, white, pinched ~80%) in the black band |

**A reel in this family that misses M1, M2 or M3 is a `fix`, however clean it looks.** The 2026-12-05 follow-ups
(electron benchmark, OSI layer, memory leak budget, rust throttle, texture dupes) were PIL dashboards with bars
filling on their own: no cursor, no editor, no camera. The reviewer passed them at 8/10 because its checklist had no
must-haves. Muk's brief for the benchmark one said "a big graph of benchmarks **that I'm working through** with
progress bars": the "I'm working through" part is the format, and it was dropped.

## 2. Make one (fast loop)

1. **Brief → spec.** Write the content as a worksim spec (`wonhee/edit/worksim/examples/` has the three that
   shipped: `chen_c.json` = the posted ER reel, `spy26c.json` = the crow's-foot version, `uml.json` = the UML reel).
   Generators: `examples/gen_chen_coherent.py` (Chen layout on a grid from a table list), `gen_coherent.py`,
   `gen_uml.py`. Aim for 10-26 entities: enough sprawl for the zoom-out to land, few enough to stay readable.
2. **Still first** (seconds, free): `uv run wonhee worksim still spec.json /tmp/s.png --at 0.5` and `--at 0.98`.
   Check layout coherence and the end state before rendering anything.
3. **Render top + keys** (~1-2 min CPU):
   `uv run wonhee worksim render spec.json top.mp4 --seconds 14 --tail 1.8 --keys keys.wav`
   (spec `"layout": "split", "height": 900` for the stacked reel; `"zoom": 1.4` for Chen shapes.)
4. **Stack** with the timeline renderer like `data/posts/2026-11-26-er-diagram/post/H_clean.json`: diagram crop
   `[195,0,885,820]` (past the palette) into `[0,0,1080,1000]`, face `in 0.3, speed 4.45, crop [405,0,1150,800]` into
   `[0,1176,1080,744]`, audio keys at -10 dB + typing bed at -5 dB, loudness -8.5 LUFS / -1 dBTP. The `make timeline`
   command lives on the `redesign` branch: `cd ~/projects/wonhee-redesign && uv run wonhee make timeline <spec> --final`.
5. **Compare against the golden before handing off**: `scripts/compare_sheet.sh golden.mp4 yours.mp4 sheet.png`
   (6 frames each, stacked). Tick M1-M8 in `STATUS.md`. Then two variants: preview (prelim caption) and blank.

## 3. Other subjects (benchmarks, dashboards, terminals, OSI stacks)

The editor can change; the must-haves cannot. A benchmark joke is a person **running** benchmarks: cursor clicks
"Run", rows start, the camera zooms into one chart, scrolls the list, types a flag into a config, re-runs, ends on a
zoomed-out wall of identical ±0.0% results. An OSI joke is a person **editing** a diagram: drag a new block onto the
stack, type "8 Subscription", wire it, zoom out.

Today `worksim` draws draw.io-style diagrams only (entity tables, Chen shapes, UML classes, components). For other
UIs, either express the subject as a diagram (an architecture or component diagram usually works and is Muk's stated
plan: "generalize it to software architecture and pump out more content"), or build a new worksim scene by reusing
`drawio.py`'s pieces (cursor_at, Tl actions, camera focus, chrome) rather than a fresh static renderer. A new scene
is code: branch, tests, then a row in DESIGN.md.

## 4. Revision history of the golden (what each round taught)

From `data/posts/2026-11-26-er-diagram/README.md` and Muk's messages, 2026-11-26 to 11-30:

| Round | Muk said | Lesson (now a default) |
|---|---|---|
| v1 → mega | "make the complex a lot more complicated, like 3x the size, and change up the order things are drawn so its not that linear… less blocky and more all over the place" | non-linear build order, big sprawl |
| spy | "make everything somehow relating to surveillance and fingerprinting" (a few too many date/time tables) | absurd *scope*, realistic *names* |
| audio | "add loud ass audio in line with clicks and keyboard usage"; "use the audio from lastdayclaudemax, isolate typing noises" | real typing hits, synced, loud |
| Muse cut | "lowk I think muse advice made it worse… the original had more character" | don't restructure on outside advice; keep the character |
| 12 s | "rerender to make the tables less, so that we can reach the end in 12s at about 40x"; then "start with some existing tables, reduce speed up to 30x" | start mid-work (`pre`), fit the arc by speed, not by cutting the end |
| E | "put the caption in the middle… make the drawing easier to see… speed up my webcam a lot" | band in the middle, diagram enlarged past the sidebar, face 4.45-5.2x |
| F | "make it louder and increase the keyboard sounds throughout it" | continuous typing bed under the keystrokes, about -9 LUFS |
| G | "reorg the erd to be more coherent" | grid layout, every table next to what it links to, build out from a core |
| H (posted) | "make it a bit slower"; "can you use the ellipse triangle rectangle diamond er diagram style" | 24x not 31x; Chen notation; camera zoom 1.4 |
| caption | "how about 67 users (1 dev account) or 5 users (1 dev account)" | the number in the caption is the punchline; offer a few |
