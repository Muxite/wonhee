<div align="center">

<img src="docs/assets/readme/covers.jpg" width="900" alt="Three things wonhee makes, side by side. worksim: a work-screen POV reel, a fake terminal of AI agents deleting and force-pushing, captioned the art of becoming dangerously self inebriated. illustrate: a talking clip in the glyph look with the one-word caption for 14 and a picture card landing on the named thing. art: three seeded effects, a Gray-Scott reaction pattern, a neon circuit and an aerial city.">

# wonhee

### one creator. one machine. a whole content studio.

**Real footage in. Finished, on-brand posts out. Every look, every format, edited for you.**

[Vision](docs/VISION.md) · [What's built](docs/DESIGN.md) · [Tools index](docs/TOOLS.md) · [Usage](docs/USAGE.md) · [Art library](docs/ART.md) · [For agents](AGENTS.md)

</div>

---

Everything on this page was made by wonhee: a work-screen reel, an illustrated talk and generated art above, the slide below, the clip further down. No stock
assets, no image generator, **no generated video**. wonhee edits what you actually shot, and makes it look like a
studio cut it.

<table><tr>
<td width="42%"><img src="docs/assets/readme/hero.jpg" alt="A swiss-style board slide rendered by wonhee: black grotesk title wonhee on off-white, shoot it // cut it // ship it, two seeded art tiles, a terminal running wonhee illustrate and wonhee cut, and 58 nodes in red."></td>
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
- **Makes every format.** Reels, carousels and covers in five looks, story cards, work-screen POV reels, product demos with a
  perfect cursor, data stills.
- **Cuts on the beat and checks the draft.** A measured beat map, timeline formats (`switch_cut`, `list_loop`),
  Instagram-style caption slots that dodge faces, a seamless-loop finder, a reel library, and review gates plus a
  review packet before you look (`wonhee beats`, `wonhee make`, `wonhee check`, `wonhee packet`).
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

## Big data for taste

Every day, thousands of creators post, and the algorithm grades every single one of them for free. That is the
largest creative experiment ever run, and its results are public. wonhee reads them.

<table><tr>
<td width="34%"><img src="docs/assets/readme/sponge.png" alt="An elegant black board slide titled 'the sponge': a flow from inspo to 1 fps sheet to card to new tool, an art tile, the three sponge commands, and a one-cent stat."></td>
<td>

```bash
wonhee sponge add ~/saved-posts https://www.instagram.com/reel/...   # files, folders, links
wonhee sponge run --max-usd 2                                        # one card per post, hard spend cap
wonhee sponge rollup                                                 # what to build next
```

The **sponge** turns a pile of saved posts into structured knowledge: the idea and why it lands, the look, the edit,
who it is for and which signal it earns (saves, shares, comments, follows). Card after card, the patterns add up
into a ranked backlog of what wonhee should learn next, and feed straight into `ideate`.

181 posts read so far, for US$1.45 in total.

It doesn't replace creativity. A bad idea stays a bad idea in wonhee. What changes is the friction: the research, the
remake recipe and the grunt work are done, so the creative part is all that's left. wonhee gets a little better with
every project, every day.

</td></tr></table>

## The whole studio

| stage | what wonhee does |
|---|---|
| **Ideas** | `sponge` (posts into cards and a build backlog), `ideate` (ideas that cite what they build on), `scout` (trend search to shot list), `larp` (any mundane task as a pro moment), `history` (what you said before), `study` and `breakdown` (frame-exact reads of a reference edit) |
| **Cut real footage** | `cut` (day-in-the-life reels: pace, exposure match, captions, key clicks), `dayx` (multi-device "day X of making Y", clap-synced, retakes dropped), `illustrate`, `dip_chain`, `word_pops` |
| **Make it look like something** | 203 seeded [art effects](docs/ART.md), `recolor` (palette pull + regrade), `filter` / `vibe` / `look`, `text_behind`, `track` (subject masks), `fruitface` (a face on any object), `depth` |
| **Formats** | `board` (carousels and covers in five looks, swiss included), `wrapped` (story cards), `worksim` (work-screen POV reels), `demo` (real sites, perfect cursor), `slop` (repo card sets), `picmerge`, `photobash`, `viz` |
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
    B --> S["Sponge: posts into cards and a build backlog"]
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
- **Innovate every day.** Learn from everything that's out there, then push past it: your footage, your subject, your
  punchline, and `sponge check` to prove the remake is yours.
- **A person posts.** wonhee prepares, checks and stops.
- **The machine does the grunt work.** A task done by hand once becomes a tool the next time.

## Where it's going

Drop your clips, the features you want shown and what you want to say into a folder, and wonhee assembles a post
worth watching to the end, then learns from how it did.
