<div align="center">

<img src="docs/assets/readme/hero.jpg" width="560" alt="wonhee: a techpunk board slide rendered by wonhee itself. Title WONHEE in the middle, HUD-framed tiles: a seeded art effect, a glyph-camera face, a terminal running wonhee sponge and wonhee illustrate, and a 58 nodes stat.">

# wonhee

### one creator. one machine. a whole content studio.

**It watches what works. It learns the lesson. It builds the tool. It makes the post.**

[Vision](docs/VISION.md) · [What's built](docs/DESIGN.md) · [Tools index](docs/TOOLS.md) · [Usage](docs/USAGE.md) · [Art library](docs/ART.md) · [For agents](AGENTS.md)

</div>

---

Every picture on this page was rendered by wonhee. The slide above is `wonhee board` in its techpunk look. The face
is `wonhee.art.glyphvideo`. The clip below is `wonhee illustrate`. No stock assets, no image generator. That's the
point.

## Why innovate when someone already learned the lesson?

Every day, thousands of people make posts, throw them at the feed, and the algorithm grades them for free. Most of
what works has already been found. It's sitting in your saved folder.

wonhee is a **sponge**. It soaks up the posts you save, squeezes out the idea, the aesthetic, the edit and the
recipe for remaking it, and turns what it can't do yet into its next feature. Then it helps you make *your* version,
with your footage, your subject and your joke, and checks that it's transformed enough to count as yours.

<div align="center">
<img src="docs/assets/readme/sponge.png" width="440" alt="An elegant black board slide titled 'the sponge': a flow from inspo to 1 fps sheet to card to backlog to new tool, an art tile, the three sponge commands, and the number of cards made.">
</div>

```bash
wonhee sponge add ~/Drive/images/aesth https://www.instagram.com/reel/...   # files, folders, reel links
wonhee sponge run --max-usd 2        # 1 frame/s sheets -> one card per post, under a hard spend cap
wonhee sponge rollup --redo          # every gap, grouped into buildable capabilities (by the free local intern)
wonhee sponge check theirs.mp4 ours.mp4   # transformed enough? frame-hash + script overlap, no model
```

Each card answers the same questions, so cards add up:

| | |
|---|---|
| **Idea** | the one line, why it works, the first two seconds |
| **Aesthetic** | palette, type, grade, texture, framing |
| **Edit** | format, pacing, the named devices (`word_captions`, `letterbox_band`, `white_flash`...) |
| **Remake** | what to film, the steps in wonhee commands, what wonhee can't do yet, how ours must differ |
| **Audience** | who it hooks, the mechanism (fear/FOMO, status, curiosity gap...), the algorithm signal it earns |

Cheap by design: a still with hand-written notes is carded by the **local intern** for $0. A reel gets one Flash call
on 1 fps sheets, about a cent. Only the posts you mark `--deep` get the full two-pass [`wonhee study`](docs/references/studies/README.md)
at 5-10 fps. The roll-up feeds `wonhee ideate`, so what the sponge learned shows up in your next ideas.

## "A picture for every named thing"

Muk dropped one reel and said *this is the kind of editing we want, but better and with more variety.* wonhee read
it at 0.2 s resolution ([the study](docs/references/studies/sponge-hero-aresluna.md)), found the rule (the speaker
is on screen a third of the time; every product, place and person he names is on screen within two frames of the
word), and became a tool:

<div align="center">
<img src="docs/assets/readme/illustrate.gif" width="270" alt="wonhee illustrate on a talking clip rendered as glyphs: one-word serif captions, and on each named thing a picture lands as a card, a letterboxed band, a split screen, a picture-in-picture, a pile of stacked cards, then a full-frame push.">
</div>

```bash
wonhee illustrate run talk.mp4 --handle @you    # transcribe -> pick cues -> collect pictures -> render
```

- The **intern** reads the transcript and picks the cue words and search queries, for free.
- **`wonhee collect`** finds the pictures: free image search, near-duplicates and tiny files dropped, ranked by
  SigLIP against the words, clip-art pushed down, provenance kept for every file. `--shot URL` screenshots the real
  site instead.
- **Seven layouts** (card, stack, band, full, split, pip, credit), white flashes, one-word serif captions with a sans
  hook, a dimmed end card. A variety rule means it never does the same move three times in a row.
- **A second look from a math explainer**: equations piling up over your head, curve slides that draw themselves,
  yellow `STEP ONE` titles, a tier board that fills in as you rank things, and a `Comment "WORD"` close
  (`--look explainer --tiers ... --cta ...`).
- **Any look is a plan file**: overlapping tracks, any spot, size, border, tilt, opacity and colour per cue.
- `plan.json` sits between every step, so a person or an agent can swap a picture or a layout and re-render.

## The whole studio

```
 discover ──▶ plan ──▶ capture ──▶ make ──▶ check ──▶ deliver ──▶ learn ─┐
    ▲                                                                   │
    └──────────────────────── the sponge ◀──────────────────────────────┘
```

| stage | what wonhee does |
|---|---|
| **Learn from others** | `sponge` (cards + backlog), `study` (frame-exact two-pass reel study), `breakdown` (measured shot list), `grab` + `inspire` (teardowns of saved posts) |
| **Ideas** | `ideate` (ideas that cite their sources), `scout` (trend search to shot list), `larp` (any mundane task as a pro moment), `history` (what Muk said before) |
| **Cut real footage** | `cut` (day-in-the-life reels: pace, exposure-match, captions, key clicks), `dayx` (multi-device "day X of making Y", clap-synced, LLM-cut, retakes dropped), `dip_chain`, `word_pops` |
| **Make it look like something** | 203 seeded [art effects](docs/ART.md), `recolor` (palette pull + regrade), `filter` / `vibe` / `look`, `text_behind`, `track` (subject masks), `fruitface` (a face on any object), `depth` |
| **Formats** | `illustrate`, `board` (carousels in four looks), `wrapped`, `worksim` (fake work-screen POV reels), `demo` (real sites, perfect cursor), `slop`, `picmerge`, `photobash`, `viz` |
| **Check** | `breakdown --golden` (pass/warn/fail against a reference), `board` layout checks, `audio --check`, `sponge check` |
| **Ship and learn** | `export`, `publish muksite`, `postgame` (insights screenshots into numbers, a post-game analysis per post) |

46 commands, 58 typed nodes, 53 agent tools. Every action is a CLI command **and** an MCP tool, so Claude, the
Paperclip agents and the Telegram bridge can do anything a person can.

## How it's built

```mermaid
flowchart TB
    A["CLI · MCP server · Telegram bridge · Paperclip agents"] --> B["Service: one function per user action"]
    B --> C["Nodes: typed, versioned, cached steps"]
    C --> D["Engines: pixels, audio, speech, shots, embeddings"]
    C --> E["Art library: 203 deterministic effects"]
    C --> F[("Store: SQLite + content-addressed media")]
    B --> G["Warm workers: models stay loaded, jobs queue"]
    B --> S["Sponge: cards, backlog, transformed-enough check"]
    S -. feeds .-> I["ideate · next capability"]
    H["gauge: CPU, RAM, VRAM and GPU traces"] -.measures.-> G
```

- **Design first.** A written [vision](docs/VISION.md), a [design](docs/DESIGN.md) with contracts and a drift
  register, and [S/M/L lanes](docs/PROCESS.md) for changes.
- **Cached and typed.** Results are keyed by node, version, inputs, parameters and model: a repeat is free.
- **Cheap models do the bulk.** A local intern on the box's GPU does planning and note-reading for $0; paid
  vision calls are short, capped per item and per run, and logged.
- **Measured, not vibed.** `gauge` profiles any job; layout checks, frame ledgers and golden compares replace
  "looks fine to me".

## Principles

- **Learn from everyone, copy no one.** Pull the lesson out of a post, then make it with your own footage, subject
  and punchline. `sponge check` measures it.
- **Real footage in.** No generated video. Pictures in a cut are real, collected with provenance, or rendered by
  wonhee's own code.
- **A person posts.** wonhee prepares, checks and stops.
- **The machine does the grunt work.** A task done by hand once becomes a tool the next time.

## Where it's going

The end state: drop clips, the features you want shown and what you want to say into a folder, and wonhee
assembles a post worth watching to the end, then learns from how it did. Next on the list is whatever the sponge's
[backlog](docs/playbooks/sponge.md#the-backlog) says the inspo needs most.
