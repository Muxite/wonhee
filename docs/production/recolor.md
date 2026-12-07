# Recolor: palette pull and regrade (`wonhee recolor`)

Pull a small colour palette out of any picture and regrade a photo or clip into it, or render the **palette-pull
reel**: a product-demo card where rings lift colours off a reference, drop them into a swatch strip, and the clip
above wipes into the new grade, beat after beat. Engine `wonhee/edit/recolor.py`, tests `tests/test_recolor.py`.
CPU only, no model, no DB.

**Name:** the format comes from ElevenLabs' **"Huedini"** palette-recolor demo (also searched as "houdini"; it has
nothing to do with SideFX Houdini). In Wonhee it is called **recolor** (Muk, 2026-12-07: "we can keep that name").

## Where the format comes from (study, 2026-12-07)

Muk sent a third-party product reel (an AI company's "recolor any image or video with a colour palette" demo, 40 s,
1080x1920, 706 likes when grabbed) and asked for "the huedini shit" in Wonhee. It is **not** SideFX Houdini (no 3D,
no simulation): it is a palette recolor demo.

What it does, from 2 fps frames and full-size stills:

- **Layout**: white card. Bold title + one grey line on top, a rounded ~4:3 video panel with an `Original` /
  product badge bottom right, then a `Color palette` label with a grey status ("Pulling the palette..." →
  "Palette applied: powdery pinks and warm peach"), a reference thumbnail with its name (left) and a swatch
  strip (right).
- **Beat (~5 s each, 7 beats)**: white-ringed sampler dots appear on the reference, the swatches fill left to right
  with the sampled colours, the status flips, the clip is now in the new grade. Same couple, new shot, new world:
  pastel pink, phosphor green, overcast teal, amber, neon magenta/cyan, crisp blue, red/blue neon.
- **Why it hits**: the premise is on screen at frame 0 (a UI that is visibly doing something), each beat is a
  small reveal with a predictable rhythm (watch the strip fill → payoff), and the reference picture makes the grade
  legible ("oh, it's *that* image's colours"). No voice needed; it loops.
- **The grade itself** is strong: the palette takes over the whole frame (walls, clothes, skin), but faces keep
  their shape because lightness is mostly kept.

## How ours works (rethought, not a copy)

| Their reel | Wonhee |
|---|---|
| model-driven palette + grade | OKLab k-means palette (colour quantization: the palette *is* a k-entry codebook), gradient map in OKLab baked into a 3D LUT |
| cinematic stock couple | Muk's own footage |
| moodboard references | references from Muk's world (worksim stills, `wonhee.art` heatmaps/terminals), named for it: Thermal throttle, Phosphor tmux, Attention map, Expert routing |
| hard change per beat | rings hop from the reference into their slot, each swatch rises as its ring lands (pop sfx), diagonal wipe into the grade (whoosh) |
| starts on `Original` | `loop: true` (default): beat 0 starts from the last palette's grade, the reel ends one frame before beat 0 comes round, so the IG replay is seamless (only the clip itself jumps). `loop: false` opens on `Original` |

Grade per pixel: `t` = where its OKLab lightness sits in the footage's 2nd-98th percentile range, target = the
palette (dark → light) as a gradient at `t` (smoothstep between stops), then `keep_luma` pulls lightness back to the
source (faces keep shape), `keep_chroma` adds back part of the source's own colour (objects stay apart), `strength`
mixes with the original.

## Use

```bash
uv run wonhee recolor palette ref.png                       # the k colours (JSON, dark to light, with ring points)
uv run wonhee recolor image photo.jpg out.jpg --ref ref.png
uv run wonhee recolor video take.mp4 out.mp4 --ref ref.png --cube look.cube   # one lut3d pass, audio copied
uv run wonhee recolor video take.mp4 out.mp4 --colors "#1b1030,#5b2a86,#e0457b,#ffb86b,#fff3e0"
uv run wonhee recolor example > spec.json                   # starter reel spec
uv run wonhee recolor reel spec.json out/stills --at 0,0.9,4.4,7   # storyboard stills (cheap, ~20 s)
uv run wonhee recolor reel spec.json out/reel.mp4                   # the reel
```

MCP: `recolor(action, src, out, ref, colors, k, strength, keep_luma, keep_chroma, at, cube, seed)`.

Reel spec keys (paths relative to the spec): `clips` (played back to back), `clip_start`, `palettes` (each `ref` or
`colors`, `name`, optional `status`, `k`, `strength`, `keep_luma`, `keep_chroma`), `title`, `subtitle`, `label`,
`pulling`, `badge_before`, `badge_after`, `beat` (s per palette), `pull` (s until the wipe), `preroll` (how far into
the first pull frame 0 is: the hook), `theme` (`light` / `dark`), `fps`, `seed`, `sfx` (pops + whooshes from
`wonhee.edit.sfx`), `clip_audio` (gain of the clip's own sound, default muted), `loop`.

## For wonhee-maker

1. Storyboard first ([storyboard.md](../playbooks/storyboard.md)): write the beats (which palette, its name, the
   status line), render `--at` stills, show Muk one sheet before the full render.
2. References carry the joke. Pick pictures whose colours are distinct from each other (warm / green / duotone /
   pastel) and whose *name* is the punchline in Muk's world. Dull dark screenshots give dull palettes: crop to the
   colourful part or use a `wonhee.art` render (`data-heat-bleed`, `data-terminal-panels`, `data-cluster-matrix`,
   `data-stripe-matrix`, `aurora-curtains` with a `--palette hue:...`).
3. Footage: Muk's own, a face in it, lit (the gradient map needs a lightness range; a flat dark clip turns into one
   swatch). Third-party footage never.
4. 3-5 palettes at `beat` 2.8 s ≈ 11-14 s. Caption goes in IG (the card leaves the lower 25% empty for it).

Measured 2026-12-07 on jifan (CPU): 11.2 s reel at 30 fps renders in 33 s; stills pass ~20 s; audio −12 LUFS.

## Limits (honest)

- Global grade only: no segmentation, so it cannot recolour "only the shirt". The reference reel's model looks like
  it does some of this; ours keeps objects apart only through `keep_chroma`.
- The gradient map follows lightness: a palette with two colours of the same lightness (e.g. red and blue at
  L≈0.6) puts them next to each other on the ramp, so the result can split-tone harshly (see "Attention map").
  That reads as a look here; tune `keep_chroma` down if it doesn't.
- Palette status text is hex codes or your own `status`; there is no colour-naming model ("powdery pinks").
- The reel layout is one fixed card (1080x1920). Other formats (side-by-side, full-bleed) are not built.
