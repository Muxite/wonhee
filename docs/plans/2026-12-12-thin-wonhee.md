# Thin Wonhee: proposal (2026-12-12, waiting on Muk)

Muk, 2026-12-12: "aim to thin the system to create simplicity where simplicity is ok, and target complexity in a
reusable manner… we arent making dozens of similar reels like a factory, we are making a smaller set of bespoke
reels." And: "theres a lot of similarities between the bespoke reels and humor and traits can be shared… but the reel
itself and the edit job is different".

So there are three layers:
- **Shared:** the taste and lessons that every reel reuses (TRAITS, PLANE, LEARNED, MUK, the goldens, the PGAs, the
  teardown/inspire reports), plus the reusable engines that make bespoke pieces cheap (worksim scenes and stack,
  breakdown, audio mastering, recolor, the art library).
- **Bespoke:** each reel's idea, script and edit, which live in its project folder.
- **Factory machinery:** generic typed nodes and chains, built in October for a pipeline that turns many inputs
  into many similar outputs. This is the layer to thin.

## How nodes work (asked 2026-12-13)

A node is a thin typed wrapper, 5 to 40 lines, around an engine function in `wonhee/edit/`, `analyze/` or `art/`. The
capability lives in the engine: chroma keying is `edit/chroma.py` (261 lines), region effects `edit/region.py`, masks
`edit/mask.py`, text behind the subject `edit/textbehind.py`, looks and filters `edit/looks.py` and `edit/filters.py`,
montage, transitions and sfx `edit/montage/` (about 1,800 lines). The wrapper adds four things:
- typed inputs and outputs, so one node's output can feed the next;
- a cache keyed on the inputs and params;
- provenance (which run and step made a file, and what was flagged);
- one uniform way for agents to call it: `wonhee node run <name>` and MCP `node_run`.

For several shared pieces, the wrapper is the only way an agent can call them. Chroma keying, for example, has no
command of its own: USAGE.md documents it as `wonhee node run chroma_key`.

## Correction to the first draft

The first draft of this plan said that 21 nodes had never run and proposed deleting them. That was wrong, for two
reasons:
- **The evidence was incomplete.** It counted outputs in the result cache, but some nodes are not cacheable. The
  `viz_*` nodes run on every `wonhee viz` (48 render steps, most recently 2026-11-01), `mask_cutout` runs under
  `viz --then cutout`, and `delivery_preview` runs from the creative worker. Steps do not record which node they
  ran, so nobody can currently say how often a node is used.
- **The wrappers are the reusable layer Muk wants to keep.** Shared filters, editing styles and CV pieces need a
  uniform, cacheable, agent-callable surface. Deleting the 21 wrappers would save about 330 lines and remove that
  surface for chroma keying, text behind the subject, region effects, montage and the rest.

## Muk's rule for nodes (2026-12-13)

Nodes are a cache of reusable features. A generalist node must be almost lossless: better than or equal to the
bespoke specialist in every way. A topic with several reels gets its own toolkit of nodes. For a one-off feature,
the agent decides whether to build the node first or to prototype with scripts and generalise later. An approach Muk
calls insufficient is never generalised. The full text is in AGENTS.md › When to make a node.

## Revised proposal

1. **Keep every node.** The node layer is the shared toolbox. Bespoke reels should call it, not rebuild pieces
   inline in per-project scripts.
2. **Make usage measurable** (built 2026-12-13, Muk said yes): each step records its node (`step.node`, migration
   0029, older chain runs backfilled), and `wonhee node usage` reports the counts. Thinning decisions rest on those.
3. **Thin the docs, not the toolbox:** fold the October-only DESIGN rows that were never built (meme reel styles,
   framing/motion, toolkit R2-R6) into one parked list.
4. **Watch for duplication:** when a bespoke edit needs a capability a node already has (keying, masks, looks,
   sfx), it calls the node. When a second reel needs a piece of a bespoke script, that piece becomes a node.

Already done: still-frame checks for moving pieces are gone. `scripts/compare_sheet.sh` is deleted, and
`wonhee breakdown --golden` writes a measured table plus a synced side-by-side video.
