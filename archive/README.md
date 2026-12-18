# archive/: parts taken out of wonhee in the feature freeze

Nothing here is imported, installed or tested: `archive/` sits outside the `wonhee` package (the wheel ships
`wonhee` and `gauge` only) and outside pytest's `testpaths`. Paths mirror where each file lived, so
`archive/wonhee/edit/fit.py` was `wonhee/edit/fit.py`. The rule that sent them here is
[PROCESS §6 Feature freeze](../docs/PROCESS.md).

## Why (the audit, 2026-12-18)

- +40,315 lines in the 14 days to 2026-12-18, against one confirmed post.
- 64 top-level CLI commands; 16 never invoked since 2026-12-04 (proxy: Bash calls in Claude transcripts). The MCP
  server (`wonhee-mcp.service`) logged no tool calls at all in that window.
- 60 nodes; 21 never ran (`wonhee node usage` on `data/wonhee.db`).

Before an item moved, it had to pass every check: no live importer outside the archived set (grep), not named by a
systemd unit (`~/.config/systemd/user`, `deploy/`), the automax `agents/wonhee-*` roles, `.mcp.json`, or a doc that
gives it as a current procedure, and no commit touching it since 2026-12-13. Anything that failed a check stayed (see
"Kept" below).

## What moved

| Item | Files (under `archive/`) | Evidence |
|---|---|---|
| `wonhee atlas` command, MCP `atlas`, `service.atlas` | `wonhee/analyze/atlas.py`, `tests/test_atlas.py` | command never invoked since 12-04; only caller besides the CLI/MCP was `clip add` |
| `wonhee clip add/list/search`, MCP `clip_add` / `clip_search`, `service.clip_add/clip_find/resolve_library`, the `lib:` hook in `service.make` | `wonhee/db/repo/library.py`, `tests/test_library.py` | never invoked since 12-04; the `component` table in the live DB has 0 rows, so no spec could use `lib:` |
| `wonhee account mark`, `service.mark_account` | (code only, in `snippets/`) | never invoked since 12-04 |
| node `poster` | `wonhee/nodes/poster.py`, `wonhee/edit/poster.py`, `test_poster_node` (in `snippets/tests.py.txt`) | never ran |
| node `text_place` | `wonhee/nodes/place.py`, `wonhee/edit/place.py`, `tests/test_place.py` | never ran |
| node `photo_fit` | `wonhee/nodes/fit.py`, `wonhee/edit/fit.py`, `tests/test_fit.py` | never ran |
| post chains `image_post`, `talking_head`, `mixed_reel` | `docs/chains/*.json`, `tests/test_post_chains.py` | `image_post` needs the archived `text_place` / `photo_fit`; all three stop at measurements (DESIGN gap) and no code loads them |
| `wonhee/edit/viz/palette.py` | `wonhee/edit/viz/palette.py` | no importer (the live OKLCH palette is `wonhee/art/palette.py`) |

`snippets/cli_mcp_service.py.txt` holds the removed CLI handlers and parser blocks, MCP tools and service functions,
verbatim. The migrations that made the `component` table stay applied (migrations are never edited).

## How to restore one

1. `git mv archive/<path> <path>` for its files and tests.
2. A node: add its module back to `MODULES` in `wonhee/nodes/registry.py`.
3. A command: paste its parser block into `_parser()` and its `_cmd_*` handler into `wonhee/cli.py`, its service
   function into `wonhee/service.py` and its MCP twin into `wonhee/mcp_server.py` (from `snippets/`); add the MCP
   tool back to `expected` in `tests/test_cli.py::test_mcp_server_tools_and_call`.
4. Set its DESIGN.md row back from `superseded` to `built`, put its TOOLS.md / USAGE.md lines back, run `uv run pytest`.
5. Under the freeze, name the posted reel that needs it in the commit.

## Kept, and why

Commands never invoked since 12-04 that stayed:

| Command | Reason kept |
|---|---|
| `creative` | live: `wonhee-creative.service` runs `wonhee.cli creative serve` |
| `download` | `service.drive_download` is live through `creative` (Telegram bridge); the CLI/MCP twins are thin (DESIGN contract 4) |
| `scout`, `go`, `resume` | AGENTS.md "Don't let features die" names scout as a capability to revive; the trend-scout plan was edited since 12-13 |
| `larp` | named in the same AGENTS.md rule (and docs/audience § Revive) |
| `demo` | built 12-15, commits since 12-13 |
| `fruitface` | built 12-15, commits since 12-13 |
| `voice`, `joke` | AGENTS.md gives them as the current caption procedure (`wonhee voice check`, then `wonhee joke new`) |
| `export` | `service.export` is how a stored carousel/images result becomes files (tests in test_carousel/test_infra rely on it) |
| `loop` | `wonhee/fx/catalog.toml` (12-17) names `wonhee.analyze.loops` as the built engine of technique `loop_seam` |
| `profile` | hands off to `gauge`, which has commits since 12-13; docs/profiling/GUIDE.md procedure |

Nodes that never ran but stayed: `take_pick` (`wonhee.edit.takes:rank_takes` is the engine of fx technique `best_take` in `wonhee/fx/catalog.toml`), `chroma_key` (AGENTS.md "key a plain wall" procedure; 12-13 footage plan P3),
`region_fx` (12-13 footage plan P3), `delivery_preview` (called by `creative_worker`, a live service), `text_style`
(imported by the live `text` and `carousel` nodes), `fx_technique`, `photobash_scene`, `mask_cutout`, `viz_wavegen`,
`text_behind` (their modules changed 12-17), `word_pops`, `frame_video`, `grid_plan` (`nodes/compose.py`, 12-14),
`dip_chain`, `join_videos`, `montage`, `sfx`, `video_fx` (`nodes/montage.py`, 12-13; splitting a shared module is
not a prune).

Dead-code candidates that stayed: `art/microkit`, `art/contourkit` and the test-only art kits (`graphkit`,
`atmoskit`, `swisskit`, `motionkit`, `ditherkit`, `mckit`, `layerkit`) are imported by effects that
`art/registry.py` loads with pkgutil; `art/catalog` and `analyze/ledgerscan` changed since 12-13;
`art/grade_cli` is the documented tool in docs/art/grade.md; `edit/worksim/examples/gen_*` are the generators the
codesweat playbook names; `mcp_server.py` runs as `wonhee-mcp.service`.

Captions: every caption module still has a live caller, so none moved. `cut beats` with `caption.engine "pil"`
(`edit/beats.py` `caption_layer`) is the canonical path; the rest are listed in DESIGN.md › Drift D31.
