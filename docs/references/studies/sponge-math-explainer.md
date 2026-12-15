# Math explainer: three reels from contact sheets (2026-12-15)

Muk sent three contact sheets (one frame every 2 s) of another creator's talking-head math explainers: "the
editing style we want our editor to be capable of". No media from them is kept in the repo; the sheets are in the
project library (`uploads/style-refs/math-explainer-{1,2,3}.jpg`).

## What the edit does

| Device | Where | How often | Wonhee |
|---|---|---|---|
| Hook title: 2-3 small white caps lines over one huge yellow line ("THE SAME CURVE / THAT PROVED / FERMAT'S LAST THEOREM") | middle of the frame, over the face | first 2-4 s | `title` cue, `*stars*` mark the big line |
| Equations float above his head, white serif TeX, no box, pile up as he talks | upper third | every few seconds while explaining | `eq` cue (`tex`), consecutive ones pile |
| Full-frame plot slide: thin white curve on a dark faint grid, P, Q, P+Q in yellow, a chord, small TeX title | whole frame | 2-8 s runs, the speaker gone | `plot` cue (curve, function, field mod p, scatter) |
| Screenshots of papers, docs, journals, a YouTube page; book covers scattered | upper third, over the head | most sources he names | `top` cue (`extra` for several, `highlight` for the yellow marker) |
| White table slide with yellow highlighted cells | full frame | once | `plot` with `light: true`, or a `full` screenshot with `highlight` |
| Keyword titles in heavy yellow caps: "STEP ONE" ... "STEP FOUR" | middle, replacing the caption | each section | `title` cue |
| B-roll cutaways: chalkboard, whiteboard, desk at night | full frame | 2-4 s | `full` |
| One word captions, bold white sans with a soft shadow | ~72% height (above the board when there is one) | always | `captions.style = "sans-word"` |
| Tier board on the lower half for the whole video; each item named pops up as a white card (yellow name above), then lands in its row | lower 45% | every item | `Plan.tiers` + `tier` cues |
| 'Comment "MATH"' with the keyword in yellow | upper third | last 2 s | `End.cta` |

The speaker stays on screen most of the time (the opposite of the reel in `sponge-hero-aresluna.md`): the inserts
sit above his head or below his chin, so the face keeps the trust and the inserts carry the proof.

## Audience

Who: students and early-career engineers who fear being the one who doesn't get the math. Mechanism: curiosity gap
plus status ("the curve that proved Fermat now protects every bitcoin wallet"); the step titles promise a path,
which earns saves; the comment keyword earns comments and DMs. Signal: saves and keyword comments.

## Built from it (2026-12-15)

`wonhee illustrate --look explainer [--tiers "..."] [--cta 'Comment "MATH"']`, and general pieces so the next look
is a plan file, not new code: tracks (cues on different tracks overlap), `box` (any spot and width), `frame`
(card, round, none), `tilt`, `opacity`, `color`, caption `font` and `color`. See `docs/playbooks/sponge.md` › Illustrate.
