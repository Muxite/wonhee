# Photobash

Several photos in, one finished picture out. Contract: [DESIGN.md](../DESIGN.md) row *Photobash*. Engine
`wonhee/art/photobash.py` (no DB, no model, CPU), CLI `wonhee photobash`, MCP `photobash`.

```bash
uv run wonhee photobash a.jpg b.jpg c.jpg --style noir --seed 3 --out data/photobash/x.jpg
uv run wonhee photobash a.jpg b.jpg --spec my.json --out x.png      # full control
```

`--style` (`dream`, `noir`, `print`, `glitch`, `film`) draws a seeded plan: image 1 is the base, the rest become
masked layers (ellipse, blob, stripe, rect, diamond, fade; random position, rotation, torn edge, blend). Change
`--seed` for another arrangement. The resolved spec lands in `<out>.json`: edit it and pass it back with `--spec`.

Spec: `size`, `seed`, `palette`, `base {image, fx}`, `layers [{image, mask, at, scale, rotate, feather, torn,
blend, opacity, fx}]`, `finish [fx]`, `post [{op, amount}]`. An `fx` item is `{effect, params?, opacity?, blend?}`
where `effect` is any art effect (`python -m wonhee.art list`; looks are `grade-*`). Blends: over, screen,
multiply, add, overlay, softlight, difference. In `base` and layers the effect sees that photo; in `finish` it sees
the composite. Grading stays in the art library's looks, never here.
