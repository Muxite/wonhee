# Sponge, collect, illustrate

How Wonhee learns from other people's posts and turns the lesson into tools and reels. Code: `wonhee/sponge.py`,
`wonhee/sources/collect.py`, `wonhee/edit/illustrate.py`, `wonhee/illustrate_plan.py`. Design rows: DESIGN.md ›
Stage 1 (Sponge, Transformed enough, Collect) and Stage 4 (Illustrate).

## The loop

```
saved posts ──▶ sponge add ──▶ sponge run ──▶ cards ──▶ sponge rollup ──▶ BACKLOG.md ──▶ build the top capability
                                                │                   └──▶ data/brief/sponge.md ──▶ wonhee ideate
                                                └──▶ remake ──▶ sponge check theirs ours ──▶ Muk reviews and posts
```

1. **Add.** `wonhee sponge add PATHS_OR_URLS [--tag aesth] [--deep] [--note "why I saved it"]`. Folders are walked
   for images and videos. Reel links are fetched with yt-dlp at run time. Photo posts (`/p/...`) fail there: run
   `wonhee grab URL` first and add the stored files.
2. **Run.** `wonhee sponge run --max-usd 2 --notes DIR...`. Each item gets 1 fps contact sheets (0.5 fps past two
   minutes) and one card. `--notes` folders are searched for lines that name the file, such as the Drive
   `images/aesth` contact-sheet notes; a still with two or more lines of notes is carded by the free local intern,
   everything else by Flash (about US$0.01-0.02 a card). Items marked `--deep` get the full `wonhee study` first
   (5-10 fps, about US$0.1-0.4). The run stops before the cap; every call lands in `data/sponge/spend.jsonl`.
3. **Read.** `wonhee sponge show [--id ID]`. Each item folder holds `CARD.md`, `card.json` and its sheets.
4. **Roll up.** `wonhee sponge rollup` rewrites `data/sponge/BACKLOG.md` and `data/brief/sponge.md`. `--redo` also
   asks the intern to group every gap into at most 18 capability themes.

### What a card holds

- **Idea**: the one line, why it works, the hook in the first two seconds.
- **Aesthetic**: palette, type, grade, texture, framing.
- **Edit**: format, pacing, devices (named, so they count across cards), audio.
- **Remake**: what to film, steps in wonhee commands, what wonhee can do now, gaps, minutes of work, and
  `transform`: how ours must differ to be ours.
- **Audience**: who it hooks, the mechanism (`fear-fomo`, `insult-challenge`, `relief`, `status`, `absurd-humor`,
  `curiosity-gap`, ...), the humor and how fresh it is, the algorithm signal it earns (`loop-watch-through`, `shares`,
  `saves`, `comments`, `follows`) and the fear it presses or relieves. See [docs/audience](../audience/README.md).
  A card's audience block describes someone else's post and stays in this shape. When an idea becomes something
  we would make, write a ContentCard instead (`wonhee card check`, [docs/audience/README.md](../audience/README.md)
  §7): `who` becomes the nearest P1-P4 segment, `signal` becomes `target_signal` (shares → `sends_per_reach`,
  follows → `follows_per_1k_reach`, comments → `keyword_comments`), `humor_freshness` becomes `format_status`, and
  `fear-fomo` becomes `pressure_cure` only if the post has a real cure.
- **Capabilities** (inspire vocabulary), **worth** 0-3 and **confidence**.

The prompt lists the 203 art effect names, so a look the art library already makes is not reported as a gap.

## The backlog

`data/sponge/BACKLOG.md` (not in git) counts devices, mechanisms and signals across all cards, lists every gap, the
remake candidates (worth 3), and the capability themes. On 2026-12-15, after 181 cards (US$1.45 in all, about half the cards free on the intern), the top themes were
text overlay presets (51 cards), video composite layouts (18; tracks, boxes and layers in `illustrate` cover much of
it now), glow and bloom (18), sky and weather masks (15), subject masks (14), motion effects (14), procedural
textures (13) and lighting grades (11). The inspo leans on awe (82 cards) and earns saves (124). Check a theme against `wonhee node
usage`, TOOLS.md and the art catalog before building it: some are already half there.

## Transformed enough

`wonhee sponge check THEIRS.mp4 OURS.mp4` before a remake goes to Muk. It fails if more than 20% of our frames are
within 10 bits (dHash) of a source frame, or more than 30% of our script's 5-word runs appear in theirs. Instagram
cuts reach for reposts; this catches the lazy remake, not the clever one. A person still judges the rest.

## Collect

`wonhee collect "macbook pro m5" "waterloo engineering building" -n 4 [--out DIR]` searches pictures (SearXNG,
then Brave if `BRAVE_API_KEY` is set), downloads in parallel, drops files under 360 px and near-duplicates, ranks with
SigLIP against the words (clip-art pushed down) and writes `provenance.json` with the source URL of every file.
`--shot https://site` screenshots the real page instead (`--dark` for dark mode). Upstream engines rate-limit bursts;
collect retries with a pause and a shorter query.

## Illustrate

From the study of one reel ([sponge-hero-aresluna](../references/studies/sponge-hero-aresluna.md)): a speaker on
screen about a third of the time, and a picture of every named thing within two frames of the word.

```bash
wonhee illustrate run talk.mp4 --handle @you   # all steps; or:
wonhee illustrate draft talk.mp4 --context "midnight hackathon at Waterloo"   # words.json + plan.json
wonhee illustrate fill talk.mp4                # collect a picture per cue
wonhee illustrate render talk.mp4 --preview    # 540 px fast pass; drop --preview for the real one
```

Everything lands in `talk-illustrate/`: `words.json`, `plan.json`, `collect/`, `illustrated.mp4`, `sheet.jpg`,
`report.json`. Edit `plan.json` (swap a picture, change a layout, move a cue) and render again. Layouts: `card`,
`stack`, `band`, `full`, `split`, `pip`, `credit`, `none`; motion `push`, `pull`, `pan`, `drift`; `flash: true` adds
a white flash frame. The report gives the share of time the speaker is covered and lists cues without a picture.

### Any look is a plan

The engine is a set of composable pieces; a new look should be a `plan.json`, not new code:

- **Layouts**: `card`, `stack`, `band`, `full`, `split`, `pip`, `credit`, `top` (above the head; `extra` scatters
  several), `layer` (a placed picture), `eq` (`tex`), `plot` (`plot` spec: `kind` curve / function / field /
  scatter, `eq` or `expr`, `points`, `chords`, `title`, `light`), `title` (`label`; `*stars*` mark the big line),
  `tier` (`label`, `tier` row; needs `Plan.tiers`).
- **Per cue**: `track` (cues on different tracks overlap, higher on top; `at` + `until` make a persistent layer),
  `box` [cx, cy, w] in frame fractions, `frame` card / round / none (bare keeps a PNG's transparency), `tilt`,
  `opacity`, `color`, `motion`, `flash`, `highlight` (yellow marker boxes on a screenshot).
- **Plan**: `captions` (style serif-word / sans-word / sans-chunk / none, `y`, `size`, `font`, `color`, `hook_s`),
  `tiers`, `end` (`handle`, `cta`, `dim`), `music`, `max_hold`.
- **Looks**: `--look explainer` (from [the math explainer](../references/studies/sponge-math-explainer.md)) sets
  bold sans captions and tells the intern about `top`, `eq` and `title`; `--tiers "The world runs on it, In your
  pocket, ..."` adds the board; `--cta 'Comment "MATH"'` the end line. Plots are written into plan.json by hand or
  by an agent: the intern does not invent graphs.

Where it plugs in: a `dayx` or `cut` talking segment can go through `illustrate` before export; a sponge card whose
edit devices name cutaways to named things or word captions points at it in its remake steps.

Known weak spots (2026-12-15): the intern sometimes cues abstract words; picture search returns stock clip art for
generic queries (ranked down, not removed). Look at the sheet before using a render.
