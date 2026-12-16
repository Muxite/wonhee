# Playbook: codesweat reels

**Codesweat** (Muk's name, 2026-12-06): a guy typing furiously, sweaty, doing way too much work over a silly or small
thing. Top: a sped-up, believable screen recording of that work in the tool it really needs. Middle: the caption band
(the silly thing). Bottom: Muk's face, sped up, grinding. The ER-diagram reel (posted 2026-11-30, "POV: designing
database for app with 5 users (1 dev account)") is the golden; the UML reel, the 2026-12-05 benchmark / OSI / leak /
rust / texture captions and lastdayclaudemax are the same idea. Golden file and frames: [GOLDEN.md](../taste/GOLDEN.md) › G1.

> Muk, 2026-12-06: "all of those reels are the same idea, I will call them "codesweat" because it's a guy typing
> furiously while sweaty doing too much work over a silly/small thing"
> Muk, 2026-12-06: "they must have a certain level of legible speed up complexity in a human order"

**The bar in one line: legible, sped-up complexity, built in a human order.**
- *Built*: the visuals are an animated simulation of the software being operated (worksim scenes, or a scripted
  terminal recorded with the lastday larp tools), never stock footage, a static dashboard, or bars filling by themselves.
- *Complexity*: by the end there is far too much (dozens of entities, hundreds of rows, a wall of runs) for the silly goal.
- *Legible*: at every moment the viewer can read what is being worked on (one area in focus, text big enough on a
  phone, the camera zoomed in to where the typing happens) even though the whole is overwhelming.
- *Human order*: the steps follow the order a person would really do them (open the thing, look, type, run, check,
  fix, re-run; draw a table, then the one it links to, then the link), with pauses, corrections and camera moves
  between them. Never all at once, never in a generator's order (row by row, left to right).
- *Sped up*: about 15-25x for the build, the reveal near real time.

**Where things go.** Local `data/projects/<date>-codesweat-<slug>/`; Drive `content/codesweat/<slug>/outputs/vN/`
(one group folder, no deeper); Paperclip tasks titled `[codesweat-<slug>] reel: …` with the `codesweat` label.

**Toolkit.**
- `wonhee worksim` scenes (`drawio` for ER/UML diagrams, `agents` for agent orchestration, `devtools` (fixed-screen Chrome DevTools) and `profiler` for memory leaks, `bench` for terminal + benchmark dashboards, `contentbrowser` for asset dupes; new scenes per §3) and
  `wonhee worksim reel` for the stack.
- lastdayclaudemax tools, for terminal subjects (benchmarks, cargo, profilers in a TUI): write a small fake script that
  prints the run into a tmux session, record it with `data/lastday-project/cuts/larp_rec.py <sec> <fps> out.jsonl`
  (no client attached), and draw it with `cuts/larp_render.py rec.jsonl out.mp4 W H speed` (ANSI colours, panes,
  status line). Typing audio: `cuts/keytype.py`; stacking reference `cuts/build_v7.py`. The ops dashboard in that reel
  (BURN $/h, 429s) was such a tmux larp. Then add a cursor/typing layer or type the commands into a pane yourself so it
  is operated, not just scrolling.

> Muk, 2026-12-06: "er diagram and uml all have the same format, me below typing furiously, something happening above"
> Muk, 2026-12-06: "how to handle zooming and panning so it looks just like a real editor takes work. all tasks for
> this POV thing have failed to live up to the original ER diagram that i published."

## Round-2 rules (Muk, 2026-12-06 16:43; apply to every active codesweat task)

> "maintain the same lower video as the super successful ER diagram code sweat video. follow the same audio
> methodology … you may make the pitch lower. keep it loud. clicks and keystrokes match the video. mouse and movement
> is not always required … you gotta think of what software we are simulating and pretending to use … try to avoid
> looking super confused, try to follow the idea of the ERD one, copy something real in a real format. the ERD one is
> near indistinguishable from a real diagram drawer program."

1. **Name the real software first** and copy it in its real format: its layout, glyphs, colours, chrome and the
   way it reacts. The ER reel is near indistinguishable from draw.io; that is the bar. No invented hybrids, no
   "dashboard of everything" that reads as confused. Skill: `.claude/skills/codesweat/SKILL.md`.
2. **Inputs and camera follow the app.** Mouse only if the real app is used with a mouse; pan/zoom only if the real
   app has a canvas or zoom feature (M1, M2). Otherwise a fixed full-screen app, sized to read on a phone.
3. **Same lower video as G1** and **G1's audio method** (`wonhee worksim reel` does both; keys pitch via spec
   `keys_pitch`; mastered about -10 LUFS, peak under -1 dB).
4. Agents / Claude subjects: Claude Code in tmux (`tmux` scene; real reference: the lastdayclaudemax screen clips in
   `data/plane/lastday/` and the larp dashboard `data/lastday-project/larp/rec1.jsonl`; Muk's reference shots in
   `data/refs/codesweat/`). Muk: "I don't think any of these examples are the best. you gotta make your own good
   looking super busy high speed agent control plane mock".

## 0. The idea: the caption's subject picks the tool (read this first)

> Muk, 2026-12-06: "the top video … is a human-like indistinguishable from a human building a UML diagram recording.
> if the subject were about ER diagram as it was, we would do that but using chen notation as an ER diagram. if its
> about doing math, id be using matlab or something (as an animation that looks like matlab). if its about using 3
> claude subscriptions, it should look like i have orchestration table for 3 agents and dozens of subagents and all
> sorts of messages are coming in, and it looks real. and all are super sped up. … its the idea and the relationships
> that matter. instead the 3 agent one is still me making UML"

The format is **caption + top video + face below**. The top video is a believable, sped-up screen recording of
**the exact work the caption describes, in the tool a real person would use for it**. The diagram editor is the tool
for diagram subjects only. Never express another subject as a diagram: that is the miss of 2026-12-06 (all five
remakes became UML builds, including the 3-subscriptions reel).

Method (relationship → storyboard → build, and the clarify-before-dispatch loop): [storyboard.md](storyboard.md).

**Step 0 of every POV piece is a Scene line**, written before any spec and confirmed by Muk in one line before full
production: `Scene: <tool> — <what the person is visibly doing> — <what the zoom-out reveals>`.

| Caption subject | Tool on screen (worksim `scene`) | What the person does | The reveal |
|---|---|---|---|
| database / ER design | draw.io, **Chen** notation (`drawio`, `chen_c.json`) | drops entities, types attributes, wires diamonds | absurd sprawl for 5 users |
| class / software design, UML | draw.io UML (`drawio`, `uml.json`) | adds classes, fields, inheritance arrows | a cathedral of classes |
| running several Claude agents / subscriptions | **Claude Code in one tmux window** (`tmux`, `tmux_osi.json`), as in lastdayclaudemax; not a web dashboard | types prompts into the lead pane, @-mentions agents, tool calls and background subagents stream in every pane; no camera, no mouse | dozens of subagents, the cost in the header, `5/5 done` |
| maths, proofs, numerics | MATLAB-like IDE: editor + command window + figure (scene to build) | types code, runs it, plots, tweaks a constant | a wall of plots for a trivial result |
| benchmarks, perf | terminal + benchmark dashboard (`bench`, `bench_electron.json`) | types the bench command, watches rows land and a wall of run-cells fill, spots a -0.3% scare, flips a flag in the diff, re-runs | 2,000 runs of ±0.0%, `no performance gain detected ✓` |
| memory leak, profiling | DevTools-style memory profiler (`devtools`, `devtools_leak.json`: fixed screen, no camera; older camera version `profiler`) | records, drills into allocations, takes snapshots | the leak is 4 bytes |
| Rust / systems tuning | VS Code-style IDE + terminal + flamegraph (`rustide`, `rust_throttle.json`) | edits code, runs, opens the flamegraph | hours of tuning, 0.3% gain |
| game asset dupes | game-engine content browser (`contentbrowser`, `texture_dupes.json`) | searches, opens, compares near-identical textures | 400 copies of one texture |

Not in the table? Ask "what app would be on Muk's screen if he really did this?" and write that as the Scene line.
If no worksim scene draws it yet, **build the scene** (a module in `wonhee/edit/worksim/`, registered in `SCENES`,
reusing the cursor, camera, key pills and keystroke audio) instead of bending an existing one to fit.

## 1. What the joke needs (the must-haves)

The joke is the contrast: absurd overengineering, done with total sincerity, for a ridiculous payoff in the caption.
The picture must sell **"a real person is doing real, hard work right now"**. That illusion is the format. Its parts:

| # | Must-have | Why | How the ER reel does it |
|---|---|---|---|
| M0 | **The tool fits the caption** (§0): a viewer would believe it is a real recording of exactly the captioned work | the joke is the relationship between caption and screen; UML under a "3 Claude subscriptions" caption makes no sense | Chen ER diagram under a database caption |
| M1 | **Operated software, not motion graphics.** Text is typed letter by letter into a real-looking app; a cursor moves, clicks, drags *if the real app is mouse-driven* (a terminal is keyboard only) | bars filling and boxes appearing on their own read as an animation, not as work | `wonhee worksim`: scripted cursor with overshoot-and-correct, press squish, drag ghost, double-click to edit, typed text with caret |
| M2 | **A camera only where the real app has one.** In a canvas editor (draw.io, Figma, a map) the person pans and zooms: to where the next thing goes, in to type, out to wire, a big zoom-out at the end. In a terminal, IDE, DevTools, dashboard or file browser there is no camera: the full app stays on screen, laid out and sized to be legible at 1080 px, and the reveal is the app's own (a scrolled wall, a thumbnail slider, a final summary) | Muk, 2026-12-06: "the reason we zoom and pan in ER is because it's a draw.io-like diagram editor. you don't need to zoom and pan around an agent dashboard (unless you introduce a feature that requires it)" | `camera: "auto"`, eased log-space zoom, `focus()` per action, the grid scales and moves with the camera, zoom % in the toolbar updates |
| M3 | **Real app chrome**: menu bar, file name, "Unsaved changes" → "All changes saved" on Ctrl+S, shape palette, search box, shortcut pills (Enter, Tab, Ctrl+S) | chrome is what makes the brain say "draw.io", not "video" | painted over the canvas every frame, so shapes run off the edges and clip like the real app |
| M4 | **Dense but plausible content**: realistic names and fields, a coherent layout (every table next to what it links to), built non-linearly (tables and links interleaved, starting from a few existing tables) | Muk: "make the ids somewhat realistic but the application genuinely absurd in scope"; "reorg the erd to be more coherent"; "mix in drawing tables and drawing relations" | `pre` tables at t=0; `order` interleaves drop/fill/edge domain by domain; `gen_chen_coherent.py` lays out on a grid |
| M5 | **Speed hides imperfections**: build sped ~24-31x, the reveal near real time | sped-up work reads as intense; jitter disappears | sim ~330 s → 14 s; `--tail 1.8` gives the zoom-out 1.8 s of video |
| M6 | **Face below: the same lower video as G1** (same take and speed, never a different clip), looking like intensive work, **mirrored and zoomed out so it sits left of Instagram's like/share/repost rail** (face centre at ~40% of the width, nothing of it at x > 920) | "speed up my webcam a lot and make it look like I'm doing intensive work"; 2026-12-07: "why they kept my face so zoomed in and didn't mirror it so that I'm not blocked by the like share repost buttons" | lastday webcam take at 4.45x; `stack.FACE_CROP` (194, 0, 1394, 960) + `face_flip` on by default, stops above the sweater crest. G1's own crop (405, 0, 1150, 800, unmirrored) is retired: it put his face under the rail |
| M7 | **Loud keyboard, synced, throughout, G1's method**: Muk's real typing, cut into hits and locked to each keystroke and click, plus a continuous typing bed; the hits may be pitched lower (spec `keys_pitch`, e.g. 0.85); about -10 LUFS | "add loud ass audio in line with clicks and keyboard usage"; "make it louder and increase the keyboard sounds throughout it" | `--keys` (cuts hits from `typing_raw.wav`), bed `lastday_v3_typing.wav` from 4 s at -5 dB, mastered to about -9 LUFS / -1 dBTP |
| M8 | **Caption native, in a band between diagram and face**, premise readable by ~2 s | caption on top covered the content; "we should put the caption in the middle" | clean file has no text; Muk types it in IG (Classic, white, pinched ~80%) in the black band |
| M9 | **Legible complexity in a human order**: one focus area readable on a phone at any moment; steps in the order a person would do them (look, type, run, check, fix), with pauses and corrections; the whole ends far too big for the silly goal | Muk, 2026-12-06: "a certain level of legible speed up complexity in a human order" | camera zooms to the cell being typed, then pulls out to wire it; tables drawn next to the one they link to; a run is typed, waited on, read, then tweaked |

**A reel in this family that misses M0, M1, M2, M3 or M9 is a `fix`, however clean it looks.** The 2026-12-05 follow-ups
(electron benchmark, OSI layer, memory leak budget, rust throttle, texture dupes) were PIL dashboards with bars
filling on their own: no cursor, no editor, no camera. The reviewer passed them at 8/10 because its checklist had no
must-haves. Muk's brief for the benchmark one said "a big graph of benchmarks **that I'm working through** with
progress bars": the "I'm working through" part is the format, and it was dropped.

## 2. Make one (fast loop)

0. **Scene line** (§0), confirmed by Muk in one line, with a still of the scene if one exists.
1. **Brief → spec.** Set `"scene"` (`drawio`, `agents`, …). Write the content as a worksim spec (`wonhee/edit/worksim/examples/` has the three that
   shipped: `chen_c.json` = the posted ER reel, `spy26c.json` = the crow's-foot version, `uml.json` = the UML reel).
   Generators: `examples/gen_chen_coherent.py` (Chen layout on a grid from a table list), `gen_coherent.py`,
   `gen_uml.py`. Aim for 10-26 entities: enough sprawl for the zoom-out to land, few enough to stay readable.
2. **Stills answer still questions only** (seconds, free): `uv run wonhee worksim still spec.json /tmp/s.png --at
   0.5` and `--at 0.98` show whether the app looks real, glyphs render and the end state is coherent. They cannot show
   the format's point (typing rhythm, cursor, camera, the build order, the hook), so never sign anything off from them.
   For a `drawio` scene, `still` and `render` also print `WARN` lines from `drawio.lint`. One warns when a connector
   runs behind a table that is not its end: connectors are drawn under the tables, so it reads as ending there.
   The other warns when connector ends share a point, because their crow's feet stack into one mark. Move tables
   until the warnings clear, or keep them deliberately for the sprawl. Both rules come from diagram-design.
3. **Render and watch** (~1-2 min CPU; this is the first real check, not a luxury):
   `uv run wonhee worksim render spec.json top.mp4 --seconds 14 --tail 1.8 --keys keys.wav`
   (spec `"layout": "split", "height": 900` for the stacked reel; `"zoom": 1.4` for Chen shapes.)
4. **Stack** (one command, does 3 too): `uv run wonhee worksim reel spec.json OUTDIR --seconds 14 --tail 1.8
   --caption "line one\nline two"` writes `blank.mp4` and `preview.mp4` in the G1 layout (top 1080x1000, black band,
   face at 4.45x, mirrored, IG-safe crop, keys -10 dB + typing bed -5 dB, two-pass mastered to about -10.5 LUFS, true peak under -0.5).
5. **Compare against the golden before handing off**, in motion:
   `uv run wonhee breakdown blank.mp4 --golden data/golden/G1-er-diagram/clean.mp4 --layout codesweat -o vN/compare.md`
   writes the measured table and `vN/compare.mp4` (golden left, yours right, in sync, IG zones outlined). Watch the
   whole video at phone size, with sound: that is where scene fit (M0), legibility, rhythm and the face position are
   judged. Any `fail` row blocks hand-off: a top half that barely moves (all five 2026-12-05 static dashboards fail at
   2-29% of G1's motion; every operated reel since passes), a still first half second, quiet or sparse typing,
   silences. Paste the table into `STATUS.md`. The golden sets the bar for the feel, not a template: the edit stays
   bespoke to its caption.
   Tick M0-M9 in `STATUS.md`. Then two variants: preview (prelim caption) and blank.

## 3. Building a new scene

A scene module exposes `timeline(spec)`, `sim_time`, `video_time`, `still(spec, at, out)` and `render(spec, out, secs,
start, tail_v)`, and its timeline carries `types`/`keys`/`press` lists so `--keys` audio locks to it. Copy the shape
of `agents.py` (a full app drawn on a world canvas, a camera that crops and zooms into panels, a cursor that clicks
and types) or `drawio.py`. Reuse their cursor, key pills and the `sim_time` warp (build squeezed ~17-24x, last 7 sim
seconds get `--tail` video seconds). A new scene is code: branch, a test in `tests/test_worksim.py`, a row in
DESIGN.md, and a line in the §0 table.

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

## 5. What the numbers say (post-game, 2026-12-06)

The golden (posted 2026-11-30, content 113), day 6 insights: **6.2K likes, 604 shares, 286 saves, 81 reposts, 43 comments,
98.5% non-followers.** It is our third breakout, after the Canada World Cup reel ("please", 2026-07-05, 417K views, 24.3K
likes, 11.4K shares) and the plane skit (1.64M views, 98.8% non-followers); every other recent reel sat at 84-92%. The audience skews older than our jargon reels (25-34 is 36% vs 27-29%): working devs. Views were not
screenshotted; the private PGA `docs/postgame/2026-11-30-er-diagram-codesweat.md` has the rest.

- **The operated build is the reach engine.** It is the first repeatable format to break out (the other two breakouts were one-off skits). Protect M0-M9
  above; do not trade them for speed of production.
- **It earns saves, not sends.** Shares were 9.7% of likes; the World Cup reel was 47%, the plane skit and the twin reel about 40%. A dev
  self-own ("5 users (1 dev account)") gets liked and saved. To lift shares, offer a caption that points at someone to
  send it to ("when my PM asks for…", "bro said…") alongside the self-own, and let Muk pick.
- **Keep the picture clean.** The twin-supabase reel's fried, see-through look got the best per-viewer rates of the jargon
  reels but only 10% of views from the Reels tab (post 98: 54%). Instagram says it recommends fewer blurry or
  low-resolution reels. A codesweat top half must stay sharp and legible; easter eggs (QR, base64) stay small.
- **Post time was not the lever:** it went out at 8:33 PM EST and still broke out.
- **Screenshot the Overview tab every time** (views, skip, sources, retention); the golden's PGA has none, so we cannot
  yet say how its 14 s held people.
