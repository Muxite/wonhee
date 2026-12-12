---
name: codesweat
description: Make or remake a codesweat reel (Muk typing furiously, sweaty, doing way too much work over a silly thing; sped-up simulated software on top, caption band, his face below). Use for any ER / UML / benchmark / agents / "POV: me doing X" reel, or when asked to build a worksim scene. Starts by working out what real software is being simulated, before any code.
---

# Codesweat reel

The bar is the ER-diagram reel (golden G1, `data/golden/G1-er-diagram/clean.mp4`): a recording near
indistinguishable from someone really using draw.io, sped up, with Muk's face below. Read
`docs/playbooks/codesweat.md` (round-2 rules, §0 table, M0-M9) and `docs/playbooks/storyboard.md` first.
Muk: "they gotta take a step back to understand what they need to make rather than blindly following."

Work in this order. Write each step's answer into the project's `STATUS.md` before moving on.

## 1. Step back: what real software is this?

Answer in writing, from the caption alone, before looking at any existing scene:

- **Real app:** what would literally be on Muk's screen if he really did this work? Name a real product and its
  look (e.g. "Claude Code agents in one tmux window", "Chrome DevTools Memory tab", "VS Code with the integrated
  terminal", "Unreal content browser", "draw.io"). If two apps are needed, say how they share the screen (tmux split,
  IDE panel), as a real person would arrange them.
- **Signatures to copy (5+):** the details that make a viewer say "that's X": layout, fonts, glyphs (`●`, `⎿`,
  `✻ Thinking…`), colours, status bars, how output streams, which numbers tick. Look at a real reference: Muk's
  shots in `data/refs/codesweat/`, the lastdayclaudemax screen clips in `data/plane/lastday/` (6 real Claude agents
  in tmux), or your knowledge of the app. Copy the real format; never invent a hybrid that "looks techy".
- **Inputs:** keyboard only, or keyboard + mouse? Only add a cursor if the real app is driven by one.
- **Camera:** does the real app have a canvas or a zoom feature (draw.io, Figma, a map, a thumbnail slider)? If yes,
  pan/zoom like a person would. If no (terminal, IDE, DevTools, dashboard), no camera: the whole app on screen,
  sized to be legible in the 1080x1000 top, and the reveal is the app's own (a final summary, a wall of results).
- **Relationship:** "the ER engine is to *designing a database* what this scene is to *<the caption's work>*". The
  silly goal, the absurd amount of work, and the reveal that makes the punchline.

If you cannot answer these from the caption and the references, ask Muk one message with your best guess and
the question (storyboard.md §4) before building.

## 2. Storyboard in human order

Beats in the order a real person would do them (look, type, run, wait, read, fix, re-run), each with what is
typed, what the app does in response, and roughly when. Sped up ~15-25x, the last ~7 sim seconds near real time.
Size the sample data to what the camera shows. Realistic names, numbers and output; dense by the end.

## 3. Build the scene

A worksim scene module (`wonhee/edit/worksim/<scene>.py`, registered in `SCENES` in `__init__.py`), or reuse one
that already copies the right app (`drawio`, `tmux`, `bench`, `profiler`, `rustide`, `contentbrowser`). Shape:
`timeline / sim_time / video_time / still / render`, with `press`, `keys`, `types` filled so keystroke audio locks to
the video. `tmux.py` is the template for a keyboard-only, camera-less app; `drawio.py` for a canvas with a camera.
Spec in `wonhee/edit/worksim/examples/`. A still test in `tests/test_worksim.py`; `uv run pytest` green.

## 4. Stills for still questions, then render

Stills can only answer still questions. `uv run wonhee worksim still spec.json s.png --at 0.05` (and 0.35, 0.7,
0.99). Open each at phone size and ask:
- Would someone who uses that app believe this is a screenshot of it? Fix anything that breaks the illusion.
- Is every line in the focus area readable? Missing glyphs (boxes) mean the font lacks them: substitute.
- Does it look busy but not confused?

Then render and watch the clip. Typing rhythm, cursor, camera, build order and the half-second hook exist only in
motion; never judge them from stills.

## 5. Render the reel (G1's lower video and audio, unchanged)

`uv run wonhee worksim reel spec.json data/projects/<date>-codesweat-<slug>/vN --seconds 14 --tail 1.8 --caption 'line 1\nline 2'`
gives `blank.mp4` (post this; Muk types the caption in IG) and `preview.mp4`, with G1's face take and speed
(mirrored and zoomed out by default so the face clears IG's like/share rail; don't override `face_crop`/`face_flip`),
G1's keystroke method (real typing hits locked to every key; set `"keys_pitch": 0.85` in the spec for lower keys)
and the typing bed, mastered loud (about -10 LUFS, peak under -1 dB). Never swap the face clip or the audio method.

## 6. Compare, tick, deliver

- `uv run wonhee breakdown vN/blank.mp4 --golden data/golden/G1-er-diagram/clean.mp4 --layout codesweat -o vN/compare.md`
  (writes `vN/compare.mp4` too). Watch it with sound: Muk's face left of centre and clear of the red rail box (x > 920)
  the whole way through, the top readable, the keys on the action. Fix every `fail` row.
- In `STATUS.md`, tick M0-M9 with one line each (M2 says "no camera: <app> has none" where that applies).
- `scripts/drive_safe.py push <dir> codesweat/<slug>/outputs/vN`.
- Hand off to `wonhee-lead` as `in_review`, with the Drive path on the first line.
