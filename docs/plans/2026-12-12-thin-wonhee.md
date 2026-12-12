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

## Evidence (node result cache, `data/wonhee.db`, read 2026-12-12)

- 56 nodes are registered. 21 have never run, as a node or as a chain step: chroma_key, content_images,
  delivery_preview, frame_video, grid_plan, join_videos, mask_cutout, montage, photo_fit, poster, region_fx, sfx,
  take_pick, text_behind, text_place, text_style, video_fx and the four viz_* nodes. The viz pictures for muksite
  are made through the `wonhee viz` CLI, which calls the engines directly, so those engines stay.
- Since 2026-10-26, only four nodes have run at all: `filter_image`, `teardown`, `ideate` and `postgame_read`.
- Over the same period, the commits went to `wonhee/edit/worksim` (44) and per-project scripts. The reels that
  shipped (the ER golden, OSI, leak, rust, bench) were built with bespoke specs on reusable engines, not with chains.

## Proposed cuts (nothing has been deleted yet)

1. **Freeze the node/chain layer.** Stop adding nodes for one-off jobs. A new capability becomes an engine
   function with a CLI/MCP entry, like `worksim` and `breakdown`. Chains remain for the few batch jobs that need
   them (teardown/inspire, filters).
2. **Delete the 21 never-run node wrappers** above. Their engines in `edit/` stay wherever a live command still uses them.
   Git keeps the history, so any of them can come back.
3. **Fold the October-only DESIGN rows** (meme reel styles, framing/motion, toolkit R2-R6 that nobody asks for)
   into a single "parked" list, so DESIGN.md describes what Wonhee is actually used for.
4. **Keep, and invest in, the reusable complex parts:** worksim scenes (one module per real app), breakdown,
   audio mastering, and the taste layer.

Already done in this pass: still-frame checks for moving pieces are gone. `scripts/compare_sheet.sh` is deleted,
and `wonhee breakdown --golden` writes a measured table plus a synced side-by-side video.
