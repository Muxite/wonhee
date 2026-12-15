# Board carousels: big serif title, tilted cards around it

Status: built (2026-12-15). Muk asked for it on 2026-12-15 ("steal this style for wonhee so that wonhee could produce
similar or better"), with an 8-slide reference carousel attached ("The Art Of Trial Reels Maxing").

## What the format is

Each slide is a board. A big serif title sits in the middle of a pure black slide. Five to seven cards sit around it,
each slightly tilted, and each has a short bold caption under it. The cards are mixed: photos, dark charts, code
windows, chat-input boxes, phone stats panels, a toggle, an outlined button, a big number, a small word stack. One
yellow accent colour marks the key word on a slide. The cover has the same title with four larger cards, and the last
slide is a call to action ("Comment “X” ..."). The slides teach a method one idea per card, so a reader can
screenshot one slide and keep it.

Measured on the 8 reference slides (1440x1920, 3:4):

| what | value |
|---|---|
| background | pure black: 60-82 % of pixels have luma below 8 |
| ink coverage (luma > 30) | 8-21 % of the slide, median 17 % |
| accent | #F0C824 (median of the toggle's yellow) |
| handle under the title | grey #797979, cap height about 2.3 % of the width |
| title | high-contrast condensed serif, two lines, about 31 % of the width wide on inner slides, about 60 % on the cover |
| captions | heavy grotesk with tight tracking, glyph size about 3.75 % of the width, line pitch about 0.92, two lines |
| card tilt | about -5 to +5 degrees, rounded corners, soft shadow |

Our version uses our own fonts (Instrument Serif title, Inter Tight captions, Noto/DejaVu mono for code and charts), our
own handle and our own content. Nothing of the reference's branding, handle, logos or pictures is used.

## Contract

- **Engine** `wonhee/edit/board.py`. Input is a JSON deck: `size` (default 1080x1440, 3:4; `4:5` works too), `theme`
  (bg, ink, muted, accent, accent2), `handle`, and `slides`. A slide has a `title` (with `*word*` for the accent
  colour), an optional `kicker` above and `sub` below, and `tiles`. A tile has a `kind`, `at` (its centre as fractions
  of the slide; omitted = the next free ring slot), `w` (its width as a fraction of the slide width), `rotate`
  (omitted = a small seeded tilt) and a `caption`.
- **Tile kinds**: `image` (cover crop, mono/dim grade, corner badges), `fan` (several images fanned out), `chart`
  (bar, line, lines, scatter, area, heat, hist; log axes; the numbers come from the spec, never invented), `code`
  (a window with a path bar and simple highlighting for markdown, YAML-ish keys and tags), `prompt` (a chat input box
  with an optional attached file chip), `toggle`, `pill`, `stat`, `flow`, `files`, `words`, `metrics` (a dark phone
  stats panel) and `text`. Any tile can sit in a `phone` frame.
- **Check, measured, not eyeballed.** Every render writes `check.json` beside the PNGs. Per slide: ink coverage
  against the reference band (warn outside 6-26 %), any caption overlapping the title, a card or another caption (fail
  above 2 % of the caption's area), cards overlapping the title (warn above 3 % of the title's area), anything outside a
  1.5 % margin (fail), caption glyphs smaller than 2.8 % of the width (warn), and the quadrant balance (warn when one
  quadrant holds under a quarter of the mean ink). The CLI exits non-zero when any slide fails.
- **Outputs** go next to the deck: `out/<stem>-<n>.png` per slide, `out/sheet.png` (all slides side by side) and
  `out/check.json`. Muk publishes; nothing here posts.
- CLI `wonhee board deck.json [--example] [--out DIR]`, MCP `board`.

## Not in scope

Motion (a board is a still carousel), and writing the copy. A model or Muk writes the deck JSON; the engine only lays
it out, draws it and measures it.
