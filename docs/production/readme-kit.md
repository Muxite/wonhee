# README kit

A README's first screen does four jobs: say what the reader gets, show it, prove it, let them try it. `wonhee
readme` makes the pictures for that from one `readme.json` per project, in one shared identity, so a family of
repos reads as one body of work while each hero stays bespoke. Engine: `wonhee/edit/readme_kit.py`.

```bash
uv run wonhee readme example > docs/media/readme.json     # starter spec
uv run wonhee readme build docs/media/readme.json         # hero.jpg, diagram.svg, curve.gif, demo.gif beside it
uv run wonhee readme shot README.md --out /tmp/shots      # <folder>-desktop.png, <folder>-phone.png
uv run wonhee readme sheet a/hero.jpg b/hero.jpg --out sheet.jpg
```

## The README shape it serves

1. `# name`, one bold value line (what the reader gets), the hero right under it.
2. The proof: one measured number vs a named baseline with its method. Never invented; a simulation or synthetic
   benchmark is labelled as one, on the hero chip and in the text.
3. A 3-line quickstart, then the demo GIF, then the diagram.
4. Dense: no FAQ, no repeated claims, common punctuation, generalist wording. Internals go to ARCHITECTURE.md.

## Spec

| Key | Renders | Fields |
|---|---|---|
| `hero` | `hero.jpg` 1600x560 | `title`, `value`, `proof` (<= 16 chars), `proof_label` (what and how measured), `kicker`, `effect` (any `python -m wonhee.art list` name), `seed`, `bleed` (art share of width, 0.62), `size` |
| `diagram` | `diagram.svg` | `title`, `note`, `hot_label`, `zones[] {label, role, modules[] {label, role, nodes[] {id, label, sub, shape, role, hot}}}`, `edges[] [from, to, label?, "hot"?]` |
| `curve` | `curve.gif` | `title`, `x_label`, `y_range`, `note`, `series[] {label, values, hot, role}`, `frames` |
| `term` | `demo.gif` | `title`, `prompt`, `steps[] {cmd, out[], hot[]}`, `font_px`; height fits the transcript |

Roles (colour): core blue, store teal, external rose (dashed), agent violet, person amber, gate orange, io slate.
Shapes: box (module), cyl (store), hex (agent or model), diamond (decision), pill (person), doc (file), cloud
(outside service). Amber means "the path that matters" and nothing else.

## Rules that came from use

- Zones are columns, modules stack inside a zone, nodes stack inside a module. Three zones and 2-4 nodes per module
  read at GitHub width (about 880 px); more than that is two diagrams.
- An edge that skips over nodes in its column routes along the zone side and its label turns vertical, so it never
  leaves the zone. Short vertical edges between modules read better without a label.
- The phone view shrinks the diagram to about a third; that is accepted (tap opens the SVG). The hero and the proof
  table must still read on the phone: keep the table to four short columns.
- A terminal GIF is a real transcript with home paths replaced by `~` and private names by roles. Copy, don't type.
- Every asset < 500 KB; heroes land at 85-120 KB, GIFs at 30-150 KB.
