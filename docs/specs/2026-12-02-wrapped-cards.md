# Wrapped-style story cards

Status: built (2026-12-02). Code: `wonhee/edit/wrapped.py`, `service.wrapped`, CLI `wonhee wrapped`, MCP `wrapped`.
Tests: `tests/test_wrapped.py`.

## Why

Year-end music recap stories are everywhere in December. Dropping a meme picture and meme text into that exact layout
reads instantly as a joke. The owner asked for the format "almost exactly", with any picture and any text.

## Contract

- Input: a JSON card (or a list). `template` is `profile` (round picture over a thermal swirl; three label/value
  slots), `stats` (square picture over holographic foil; two top-5 lists and two label/value slots), `songs` (heading
  plus up to five rows of picture, title and subtitle, the pictures shrinking row by row) or `artist` (a tilted pastel
  trading card: round picture, big condensed name, two stats with an optional pill, text on the card's edge). `image`, `focus`,
  `accent` (`green` | `pink` | `purple` | `#rrggbb`; default per template), `gradient` (override), `seed`, `fields`, `captions`, `footer`,
  `footer_text`. Unknown keys are refused. `wonhee wrapped --example profile|stats|songs|artist` prints a starter. Relative picture paths (including song
  rows) are read next to the spec file.
- Output (into `out/` beside the spec unless `--out`): a 1080x1920 PNG per card; with `--post` also a 1080x1350
  feed version (the whole card, rounded, on a blurred copy of itself); with `--video` also an H.264 loop (default 6 s, 30 fps) where only the gradient
  drifts. Frame 0 and frame N are the same field, so the loop has no seam.
- Text that does not fit wraps (values) or ends in `...` (list items, the two bottom values), as the original does.
- Captions are Instagram Classic-style labels (Inter ExtraBold on black, one box per line). `font: tight` is a narrower
  stand-in for the condensed caption some phones show. Colour emoji are not drawn: add them in Instagram.

## Measurements (friends' story screenshots, 1080 px wide, card from y=150)

| Thing | Value |
|---|---|
| Card | 1080x1920 (the rounded corners in screenshots are Instagram's UI, not the card) |
| Background | `#1f201e` |
| Accents (median of value text) | green `#d1f684`, pink `#ef9690`, purple `#a39ee0`; labels mixed 35% toward grey, footer 12% darker |
| profile | circle centre (540, 490) r 378; label baselines 1133 / 1435; value baselines 1225 / 1525, line pitch 77; columns x 80 and 565, wrap 440 (columns) / 850 (wide) |
| stats | square left 162 top 105 side 756; list label baseline 1112, items 1180 + 56 n, item name at +41; bottom label 1532, value 1620 |
| songs (clean export) | heading baseline 428, centred; rows from y 507, picture 244 px at x 140 shrinking 24 px a row, 2 px apart; number centred at x 93; title baseline row centre -11, subtitle +35, text 33 px right of the picture |
| artist (clean export) | card 905x1260 at (92, 318), tilted 2.4° clockwise, top-left corner radius 330, others 46; edge strip from x 848; circle centre (475, 686) r 306 with a pale ring; name baseline 932 on the card; divider 1030; stats at x 28 and 323 |
| Footer | mark centre (120, 1835) r 52; URL right edge 1013, baseline 1853 |

Font: the original's own typeface is proprietary. Figtree (bundled, OFL) at ExtraBold with -0.035 em tracking matches the
text widths within about 2.5%: a 12-letter word 362 px original vs 368 ours, a 22-character line 676 vs 692, the URL
567 vs 581, a 20-character list item 378 vs 372. Letter shapes
differ in detail (the original's `t` and `y`). The extended headings and song titles use Unbounded Bold (round and
wide like the original, a little narrower, so set larger). The artist card's tall condensed face is Archivo at width 62
stretched 1.2x vertically. The three-arc mark is drawn from geometry, there is no logo file.

## Working folders

Each set lives in `data/wrapped/sets/<date>-<slug>/`: the JSON specs at the top, pictures in `assets/`, renders in
`out/`. Reference screenshots are in `data/wrapped/refs/`. `data/wrapped/README.md` lists the sets and their status.

## Not built

My Top Albums (collage of overlapping covers) and the Audio Twin card. Same engine; each needs its own layout function.
