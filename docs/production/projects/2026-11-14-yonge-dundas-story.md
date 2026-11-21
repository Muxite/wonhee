# Yonge-Dundas story, "five days out" (2026-11-14)

Quick same-day Instagram story set from the owner's night photos at Yonge & Dundas (GTA VI billboards read Nov 19,
2026, so the hook was "5 days"). Not the real edit: a fast pick, a vibe, and four looks to choose from.
Creative project id 5. Media in gitignored `data/projects/2026-11-14-yonge-dundas-story/` (`originals/`, `renders/`,
`grade.py`, and the options page `yonge-dundas-story.html`, also published as an artifact).

## Vibe and picks

Neon city on a wet night, last week before the launch. Palette from the frames: TTC red, Yonge-sign blue, billboard
lilac, wet asphalt. Order: the hook (TTC sign + both billboards + ambulance, crop centre 0.45), the long-exposure
crosswalk (0.55), the streetcar crossing (0.68). All cropped 9:16 from the 4:3 originals. Passed on: the wide
billboard shot (same scene as the hook) and the green-windows streetcar (runner-up, clashes with the palette).

## The four looks (`grade.py`, numpy only)

| Look | Recipe |
|---|---|
| Neon Night | S-curve (k 0.9), saturation x1.32, shadows toward blue and highlights toward magenta, bloom (>70% at 45%, 30 px, plus >85% at 25%, 8 px), vignette 0.4 |
| Redline | Everything mono except saturated reds (hue within 18 deg of red fading out by 40 deg, saturation gate 0.35 to 0.65, x1.5), black point 0.04, x1.15, S-curve, slight cool cast, bloom, vignette 0.5 |
| Warm Film | S-curve 0.5, saturation 0.88, warm cast, lifted blacks, red halation on highlights, grain, vignette 0.45 |
| Straight | The owner's enhanced exports, cropped only |

Known weakness: Neon Night turns the ghost crosswalk yellow because the pavement was already warm. Pull orange and
yellow down in Lightroom. Lightroom equivalents were written up for the owner in the session (curve, saturation 25-30,
colour grading blue/magenta, masked negative clarity and dehaze for the glow).

## Not yet done

Result and post-game analysis once it posts (PROCESS §5).
