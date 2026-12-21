# Playbook: board carousels (and collage carousels in general)

For any still carousel of designed slides: the "one method per card" board (big title in the middle, tilted cards
with captions around it) and collage looks built on it. Engine and contract:
[spec](../specs/2026-12-15-board-carousel.md). Read [MUK.md](../taste/MUK.md) and the storyboard method first, as for
any deliverable.

## 1. Pick the look, then the subject

| look (`style`) | what it is | use it for |
|---|---|---|
| `elegant` | pure black, condensed serif title, slight tilts, one yellow accent word, grotesk captions | teaching a method; anything that should feel expensive and calm |
| `chaos` | consistent chaos: cream paper, taped cards, polaroids, paper-strip captions, marker scribbles, stamps, red + blue only | energy without mess: overlap is allowed, but every slide uses the same two colours and the same frame |
| `y2k` | 2000s/2010s: glossy pastel gradient, retro window chrome, chrome title, sparkles, starbursts, digicam grade | nostalgia, "my first website", memes |
| `win98` | Windows 98 desktop: flat teal ground, grey bevelled windows with navy title bars, error/question dialogs (`dialog` tile: `label` title, `role` icon error/warn/info/question, `text`, `items` buttons, `hi` default button, `aspect` for equal heights), taskbar + desktop icons + cursor as decor, yellow tooltip captions | a failure log, "what went wrong", any joke about software; copy is one real message per dialog, the caption is the fix |
| `techpunk` | noise-shader background, HUD frames with corner brackets, mono type, glitch title, scanlines, acid green | tech subjects, builds, systems, data |

"Consistent chaos" means the slide looks loud, but the rules are fixed: one palette, one frame, one caption style,
one font pair across all slides. Chaos in placement, never in the system.

Subject first, look second: the look serves the subject. A carousel needs a reason to swipe (a list, a sequence, a
reveal on the last slide) and something worth saving.

## 2. Write the deck

`uv run wonhee board --example elegant > deck.json` gives a starter. The deck lives in the project folder
(`data/projects/<date>-<slug>/deck.json`) with its pictures in `assets/`; outputs land in `out/` beside it.

- **4 slides** unless the brief says otherwise: cover (title + 4 big cards), 2 body slides (5-7 cards), last slide
  (payoff or call to action: `kicker` + big quoted word + `sub`).
- **One idea per card**, caption at most ~6 words, two lines. Mark the key word with `*word*` (accent) or `~word~`.
- **Real pictures beat generated ones.** Use our own renders, frames from our reels (`"src": "reel.mp4@3.2"` takes the
  frame at 3.2 s; `contact_sheet` to find it), `worksim still`,
  real charts. `art:<effect>` and `shader:warp|fbm|bands` are for texture and backgrounds, not for pretending to be a
  photo.
- **Every number on a card comes from a source** (postgame REGISTRY, insights screenshots, a measurement) and the
  source goes in STATUS.md. The engine never invents a value, and neither may the deck.
- Mix tile kinds: at least one picture, one "UI" tile (code, prompt, metrics) and one bare tile (stat, flow, toggle,
  words, files) per body slide; that mix is what makes the reference format readable.
- Leave the centre band for the title. Use `title_w` (0.3-0.5) to size it.
- `--style` re-renders the same deck in another look, which is the cheapest way to compare looks before committing.

## 3. Check (measured, not eyeballed)

`uv run wonhee board deck.json` prints each slide's measured check and writes `out/check.json`:

- `fail` (must fix): a caption outside the margin, on the title, on a card, or on another caption.
- `warn` (look at it): ink coverage outside the reference band (6-26 % on dark slides), cards on the title, a tile
  running off the slide, decor covering text, small captions, an empty quadrant.

Zero fails is the floor, not the bar. Then open `out/sheet.png` and the slides at phone size (a 3:4 slide is shown
about 390 px wide): can each caption be read in one glance, and is there one thing on each slide the eye lands on
first?

## 4. Deliver

`out/<stem>-<n>.png` (1080x1440, 3:4: Instagram crops nothing) are the upload files; `sheet.png` is for review only.
The lead pushes the passed version to Drive beside its inputs (`scripts/drive_safe.py push --new-project`). Muk
publishes.

## Extending the engine

A new tile kind, frame, decor or look goes in `wonhee/edit/board.py` with a test in `tests/test_board.py` and a line
in the spec. A look is a `STYLES` entry (a Theme default); prefer adding a look over special-casing a deck.
