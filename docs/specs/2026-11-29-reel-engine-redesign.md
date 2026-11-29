# Reel engine redesign: fewer rounds per reel (2026-11-29)

Status: **proposed** (L lane, needs the owner's approval section by section; built in sprints, merged often).
Builds the approved-not-built "Video timeline + `render`" row in DESIGN.md › Stage 4, and absorbs the proposed
"Meme reel styles" row. Owner brief, 2026-11-29: bring human time per reel down, at up to about $5 of API spend a
reel; get the joke, the beat and the loop right without rounds of correction; Instagram-like captions; meme and
clip switch-cuts; room to grow into "hook + walkthrough" and "hook + shill an open-source tool" formats.

## 1. What goes wrong today (evidence)

From the owner's messages in 15 sessions (2026-10-26 to 11-29), counted as correction turns after a delivered render.
The plane skit took about 25 rounds, the ER/UML reel 11, and GTA 6 "J" 12.

| cause | owner corrections | root cause in the system |
|---|---|---|
| wrong timing, beat or loop point | ~14 | agents cannot hear; Gemini's beat times were wrong (140 bpm, drop 2.8 s; real: 130 bpm, drop 4.6 s); grids hand-measured and hardcoded per project |
| caption wording and voice | ~15 | preferences restated every project; no voice memory |
| caption doesn't look like Instagram | ~9 | no Classic/Modern replica, label drawn as separate boxes, scripts fall back to ffmpeg `drawtext` + Liberation Sans |
| misread the premise or the joke | ~8 | no written joke structure before building; no confirmation step |
| framing, crop, layout | ~7 | layout guessed instead of measured from the reference |
| too many effects | ~6 | defaults lean to "more"; memory note says simple wins |
| sent without watching | ~5 complaints; 71 agent messages admit it | no automatic review of the render |
| tools lost, one-off scripts | ~5 | about 40 scripts under gitignored `data/` (beat loops, match cuts, counters, ledger captions, keyed composites) re-written per post |

The code audit agrees: about five separate renderers with separate schemas, one clip per `compose_video`, no
multi-track audio, no music analysis, no component library, no render review, two reel-unrelated skills.

## 2. Principles

1. **A reel is a spec, not a script.** One JSON timeline per variant; one renderer. A correction becomes a one-number
   edit ("cut at beat 5, not 4"), never a new `build_v7.py`.
2. **Measure *when*, ask *what*.** Times come from the waveform, word timestamps, scene cuts and motion energy.
   Vision and language models describe what happens and judge the joke; they never set a cut time.
3. **Look before sending.** Every render passes automatic gates and a model viewing, and ships with a review packet
   the owner can judge on the phone in under a minute.
4. **Confirm the joke once, cheaply.** A six-line joke card before any footage work. One owner reply, not ten renders.
5. **Remember taste.** Caption voice, house style and rejected ideas live in files the agent loads, so nobody restates them.
6. **Formats are templates.** A proven format (sound-locked list, switch-cut, POV reaction) is a template that compiles
   to a timeline, with its sound or meme from the library. New ideas start from a template.
7. **Spend money where it buys rounds.** Strong models for jokes and review, cheap ones for watching, $0 for measuring.

## 3. Architecture

```
idea / reference reel / clip
   │
   ├─ atlas ───────── measures every source: beats, gaps, drops, words, shots, motion, faces, safe space   ($0)
   │                  + a VLM log of what happens (cached)                                           (~$0.01/clip)
   ├─ library ─────── reusable memes and sounds with in/out, drop offset, audio role, tags, provenance
   ├─ joke card ───── premise · expectation · subversion · landing beat · footage needed · caption  (owner OKs)
   │                  ideas ranked from a matrix by a strong model, voice rules loaded               (~$0.30)
   ├─ template ────── format → timeline spec (times can say "beat 5", "drop", "word 'snap'", "gap end")
   ├─ render ──────── one ffmpeg graph: draft 540p (seconds), final 1080p once
   ├─ gates + viewer ─ automatic checks + a VLM watching the draft against the joke card           (~$0.02)
   └─ packet ──────── small mp4, contact sheet, beat strip, what was checked → owner's phone
```

### 3.1 Atlas: what is in each source (`wonhee atlas <file>`)

One JSON plus pictures per source file, cached by content hash:

- **beats** (built, `wonhee beats`): tempo, tracked beats, gaps, drop candidates, a strip picture. Measured 2026-11-29 on
  the Trndsttr reference: 129.2 bpm (hand 130), beats within about 70 ms of the hand-tapped ones, gap 3.96–4.62 s, drop 4.66 s.
- **words**: whisper word times (exists: `speech_subs`). For speech clips this replaces beats.
- **shots and motion**: scene cuts (ffmpeg `scene`), motion energy per frame region, stillest and busiest spans,
  first/last frame similarity for loops (exists in pieces: `motion_framing`, `video_facts.py`, `motion_energy.py`).
- **space**: face and person boxes, the quiet area for a caption (exists: `text_place`, `edit/place.py`).
- **semantics**: a VLM log of what happens, with times treated as approximate and snapped to measured events.

### 3.2 Library: memes and sounds as components

A `component` table plus files under `data/library/`: kind (meme clip, sound, reaction, b-roll), in/out, **anchor**
(the moment that matters, e.g. "drop at +0.12 s"), audio role (keep, replace, mute), tags, source URL, credit, and
which templates use it. `wonhee clip add <file> --anchor drop` measures the anchor with the atlas; `clip search
"arms up drop"` finds by tag or embedding. Seeds: the black-and-white arms-up man, the wake-up clip, the Cordae snap,
the turn-toward and turn-away walk pair. Third-party media stays in `data/`, never in git (VISION › Never).

### 3.3 Timeline spec (EDL v1) and one renderer

```json
{"canvas": [1080, 1920], "fps": 30, "duration": "beats:8",
 "clock": {"audio": "lib:trndsttr", "beats": "atlas"},
 "video": [
   {"src": "take:sleep", "at": 0, "until": "drop", "fit": "cover", "loop_seam": true},
   {"src": "lib:bw-arms-up", "at": "drop", "anchor": "drop", "audio": "keep"}],
 "audio": [{"src": "lib:trndsttr", "at": 0, "seq": [1, 2, 3, 4, 3, 4, 3, 4], "unit": "beat"}],
 "text": [{"style": "ig.classic", "label": "white", "at": 0, "until": "end",
           "lines": ["haiku 5.5", "sonnet 5.5", "fable 5.1"], "change": "beat"}]}
```

- Clips: `src` (take, library or file), `in`/`out`, `at`, `speed` or `ramp`, `reverse`, `freeze`, `fit`
  (cover, contain, crop box), `place` (full, top/bottom split, picture-in-picture box), `key` (chroma colour), `audio`
  (keep, mute, gain, duck).
- Times are numbers or references resolved through the atlas: `beat:N`, `drop`, `gap.end`, `word:"snap"`, `cut:N`,
  `end`. Resolution snaps to the nearest video frame and is written back, so the render log shows real seconds.
- Audio is multi-track: each clip may keep its own sound across the cut (the switch-cut), plus a bed that can be
  re-sequenced by beats (the never-drop loop) and ducked.
- One ffmpeg `filter_complex` per render. Draft at 540×960 for every iteration, final 1080×1920 once. Text and
  overlays are pre-rendered PNG states (the existing `compose` approach), so the renderer stays one graph.
- `compose_video`, `montage` and `join_videos` keep working; templates move to the timeline over time.

### 3.4 Captions that look like Instagram

Measured from the owner's screenshots (Samsung, Reels editor, 2026-11-29; full write-up in
`docs/production/ig-text.md` when built):

| style | look | open lookalike (by width ratios + eye) | cap height / line pitch |
|---|---|---|---|
| Classic | heavy grotesque, very tall x-height (0.755 of cap) | Inter 800 or Schibsted Grotesk 700 (within ~3–4% on 9 row widths) | pitch 1.70 × cap |
| Modern | condensed grotesque, medium weight | not matched yet (best fixed weight Oswald 400 at ~6%); next: fit a variable font's width and weight | pitch 1.55 × cap |

- **Label shape:** one merged outline, not a box per line. Each line gets a rounded rectangle, the rectangles touch
  with no gap, and every step between lines of different widths gets a concave rounded fillet. Four modes per style:
  none, white label with black text, black label with white text, outline (text with a contrasting stroke).
- **Emoji are baked from the creator's phone** (Samsung glyphs in the screenshots), so a Noto or Apple emoji in
  our render is what a viewer would see on someone else's reel, not ours. Use Samsung-like rendering or avoid emoji.
- Box drawing, blocks and "fancy Unicode" fall back to the phone's system font: fine as a look, not for alignment.
- Styles are named (`ig.classic`, `ig.modern`, ...) with the measured size, pitch, padding and radius as numbers, so a
  render can be compared against a screenshot in a test.

### 3.5 Joke card and taste memory

Before any footage or render work on a new idea:

```
premise:      bro asleep while every new model drops
expectation:  the trend sound promises a wake-up on the drop
subversion:   the drop never comes; it loops
lands at:     beat 4 (the gap); the viewer waits, the clip restarts
footage:      one locked shot, asleep, same pose at start and end
caption:      list of model names, one per beat
```

- The agent writes it from the idea plus the reference (atlas of the reference reel), names the template, and asks the
  owner one question if something is ambiguous. One OK from the owner, then building starts.
- **Idea matrix:** for a topic, generate many variants across (format × premise × closer), rank them with a strong model
  against the voice rules and past results, show the top 5 joke cards. The owner's "make the best 50%" ask.
- **Voice rules** (`docs/production/voice.md`): distilled from corrections, e.g. "peak overconfident larp, never admit
  failure"; "name the model in way too much detail"; "lowercase, no full stop, lines break mid-phrase"; "English only";
  "no comment bait". Every caption-writing call loads it; every new correction becomes a line in it.

### 3.6 Gates, viewer and the review packet

Automatic gates on every draft (all measured, $0): length in range; the ending is not cut mid-word or mid-beat; cuts
land on their beats to within one frame; loop seam score (first vs last frame, and audio continuity); caption inside
safe zones and on screen for its reading time (about 0.3 s a word, at least 1.2 s); loudness and true peak; no black or
frozen frames that weren't asked for.

Then a **viewer** pass: a VLM watches the 540p draft with the joke card and answers fixed questions ("what happens at
the drop?", "does the caption match what is on screen?", "is the premise clear by 2.5 s?"). Anything it says about
timing is checked against the atlas before it counts.

The **packet** sent to the owner: the draft (under 8 MB), a contact sheet, the beat strip, the gates' results and a
line of what was and was not checked. The owner replies in words; the agent edits the spec.

### 3.7 Formats on the roadmap (templates)

| code | format | from |
|---|---|---|
| F1 | caption on a loop (one line, one clip, one sound) | content-strategy T1 |
| F2 | sound-locked list (A, B, C ... X on the beat; payoff or static no-payoff loop) | wakeup / Trndsttr |
| F3 | switch-cut: own take → meme clip at a beat, the meme's audio continues, caption stays | lcs-snap, cutaway |
| F4 | POV reaction text over a reaction clip, optional black-card hold | content-farm teardown |
| F5 | hook + walkthrough: a hook line, then a screen recording or repo tour with auto zoom to the cursor | owner, 2026-11-29 |
| F6 | hook + shill: a hook line, then the tool's demo, with the credit and link card; most posts stay non-paid | owner, 2026-11-29 |

## 4. Money per reel (target under $5, typical about $1)

| step | model | cost |
|---|---|---|
| atlas measuring | local (librosa, whisper, ffmpeg) | $0 |
| VLM log of each source and reference | gemini flash-lite class | ~$0.005–0.02 each |
| idea matrix + ranking + joke cards | strong model | ~$0.20–0.50 |
| caption variants against voice rules | strong model | ~$0.05 |
| viewer pass per draft (3–5 drafts) | gemini flash class | ~$0.02–0.10 |
| grabbing references | Apify | as today |

The run cost cap (`cost_cap_usd`, default $1) is raised per reel project to $5, logged per call as now.

## 5. Sprints (each ends with a real post, merged to main)

1. **Measure and caption** (started 2026-11-29): `wonhee beats` ✓ (commit 0da24bf); IG Classic and Modern styles with the
   merged label; timeline v0 renderer with F2 and F3, accepted on the wakeup and lcs-snap projects.
2. **See before sending:** atlas command; gates; viewer; review packet; library table with the four seed components.
3. **Get the joke:** joke card step; voice rules file from the correction log; idea matrix and ranking.
4. **Beyond memes:** F5 walkthrough (screen recording zoom-follow, code highlight) and F6 shill (demo + credit card).
5. Promote or delete every script under `data/*/tools`; move F1/F4 and the old reel styles onto the timeline.

## 6. Decisions for the owner

1. Approve the direction (spec, not scripts; joke card before building; the review packet), or change it.
2. Can you get the real Instagram Sans files? Meta publishes them for brand use; whether a creator may use them in
   their own reels is a licence question for you. Without them we ship the open lookalikes above.
3. Which first real post should sprint 1 be judged on: the wakeup static loop (F2) or the lcs snap (F3)?
4. Budget: is "up to $5 a reel, about $1 typical, logged per call" right?
