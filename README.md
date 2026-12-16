<div align="center">

<img src="docs/assets/readme/covers.jpg" width="100%" alt="Ten vertical covers side by side, all made by wonhee: a work-screen POV reel with a memory profiler over the face, a day-in-the-life terminal shot, a graded food close-up, a talking marker with a face, the recolor palette tool, a night street vlog with captions, an equation floating over a face, a curve slide drawing on, a glyph-camera face and a glitched GitHub page.">

# wonhee

### one creator. one machine. a whole content studio.

**Real footage in. Finished, on-brand posts out. Every look, every format, edited for you.**

[Vision](docs/VISION.md) · [What's built](docs/DESIGN.md) · [Tools index](docs/TOOLS.md) · [Usage](docs/USAGE.md) · [Art library](docs/ART.md) · [For agents](AGENTS.md)

</div>

---

Everything on this page was made by wonhee: the covers above, the slide below, the clip further down. No stock
assets, no image generator, **no generated video**. wonhee edits what you actually shot, and makes it look like a
studio cut it.

<table><tr>
<td width="42%"><img src="docs/assets/readme/hero.jpg" alt="A techpunk board slide rendered by wonhee: the title WONHEE in a HUD frame, a seeded art effect, a glyph-camera face, a terminal running wonhee illustrate and wonhee cut, and a 58 nodes stat."></td>
<td>

### What it does

- **Cuts your day into a reel.** Drop in the footage from a phone, a laptop and a screen recording; wonhee syncs
  them, finds the good takes, drops the retakes, matches exposure, paces the cut and captions it.
- **Illustrates you while you talk.** Every product, place and person you name lands on screen as you say it:
  cards, bands, splits, picture-in-picture, full-frame pushes, white flashes, one-word captions.
- **Explains like a teacher.** Equations that pile up over your head, curve slides that draw themselves, yellow
  `STEP ONE` titles, a tier board that fills in as you rank things, a `Comment "WORD"` close.
- **Grades and styles.** Steal a palette from anything you stare at, 203 seeded art effects, film looks, text
  behind the subject, subject masks, depth, a face on any object.
- **Makes every format.** Reels, carousels in four looks, story cards, work-screen POV reels, product demos with a
  perfect cursor, data stills.
- **Checks its own work.** Layout collisions, safe zones, audio levels, frame-by-frame compares against a
  reference cut, so nothing ships broken.

</td></tr></table>

## A picture for every named thing

<table><tr>
<td width="30%"><img src="docs/assets/readme/illustrate.gif" alt="wonhee illustrate on a talking clip rendered as glyphs: one-word serif captions, and on each named thing a picture lands as a card, a letterboxed band, a split screen, a picture-in-picture, a pile of stacked cards, then a full-frame push."></td>
<td>

```bash
wonhee illustrate run talk.mp4 --handle @you                       # the fast-cut look
wonhee illustrate run lecture.mp4 --look explainer \
    --tiers "S,A,B,C" --cta 'Comment "MATH"'                         # the explainer look
```

One command turns a talking clip into an edited reel: it transcribes you, decides what to show and when, finds a
clean picture of each thing (or screenshots the real site), and renders the whole cut in one pass.

- **Thirteen layouts**: card, stack, band, full, split, pip, credit, free-placed layers, pictures above your head, equations, plot
  slides, keyword titles, tier items. A variety rule keeps the rhythm from repeating.
- **Any look is a plan file.** Overlapping tracks, any spot, size, border, tilt, opacity and colour per cue. A new
  editing style is a JSON file, not new code.
- **You stay in control.** `plan.json` sits between every step: swap a picture, move a cue, change a layout, render
  again.

</td></tr></table>

## The whole studio

| stage | what wonhee does |
|---|---|
| **Ideas** | `ideate` (ideas that cite what they build on), `scout` (trend search to shot list), `larp` (any mundane task as a pro moment), `history` (what you said before), `study` and `breakdown` (frame-exact reads of a reference edit) |
| **Cut real footage** | `cut` (day-in-the-life reels: pace, exposure match, captions, key clicks), `dayx` (multi-device "day X of making Y", clap-synced, retakes dropped), `illustrate`, `dip_chain`, `word_pops` |
| **Make it look like something** | 203 seeded [art effects](docs/ART.md), `recolor` (palette pull + regrade), `filter` / `vibe` / `look`, `text_behind`, `track` (subject masks), `fruitface` (a face on any object), `depth` |
| **Formats** | `board` (carousels in four looks), `wrapped` (story cards), `worksim` (work-screen POV reels), `demo` (real sites, perfect cursor), `slop` (repo card sets), `picmerge`, `photobash`, `viz` |
| **Check** | `breakdown --golden` (pass/warn/fail against a reference), `board` layout checks, `audio --check`, `card check` (who it's for, what it earns) |
| **Ship and learn** | `export`, `publish muksite`, `postgame` (insights screenshots into numbers and a post-game analysis per post) |

46 commands, 58 typed nodes, 53 agent tools. Every action is a CLI command **and** an MCP tool, so Claude, the
Paperclip agents and the Telegram bridge can run the whole studio on their own, end to end.

## How it's built

```mermaid
flowchart LR
    A["CLI · MCP server · Telegram bridge · Paperclip agents"] --> B["Service: one function per user action"]
    B --> C["Nodes: typed, versioned, cached steps"]
    C --> D["Engines: pixels, audio, speech, shots, embeddings"]
    C --> E["Art library: 203 deterministic effects"]
    C --> F[("Store: SQLite + content-addressed media")]
    B --> G["Warm workers: models stay loaded, jobs queue"]
    H["gauge: CPU, RAM, VRAM and GPU traces"] -.measures.-> G
```

- **Design first.** A written [vision](docs/VISION.md), a [design](docs/DESIGN.md) with contracts and a drift
  register, and [S/M/L lanes](docs/PROCESS.md) for changes.
- **Cached and typed.** Results are keyed by node, version, inputs, parameters and model: a repeat is free.
- **Runs local first.** A model on the box's own GPU does the planning for free; paid calls are short, capped and
  logged.
- **Measured, not vibed.** `gauge` profiles any job; layout checks, frame ledgers and golden compares replace
  "looks fine to me".

## Principles

- **Real footage in.** No generated video. Every picture in a cut is real, credited, or drawn by wonhee's own code.
- **Inspired, never copied.** Good editing is a craft anyone can learn from. wonhee takes the lesson and makes
  something that is yours: your footage, your subject, your punchline.
- **A person posts.** wonhee prepares, checks and stops.
- **The machine does the grunt work.** A task done by hand once becomes a tool the next time.

## Where it's going

Drop your clips, the features you want shown and what you want to say into a folder, and wonhee assembles a post
worth watching to the end, then learns from how it did.
