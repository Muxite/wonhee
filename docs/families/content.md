# Task family: Wonhee content

Reels, stories, feed posts, carousels and photo sets for Muk's Instagram (and muksite, which Muk
publishes himself). Every Paperclip task in the `Wonhee content` project is one deliverable in this
family. Any agent (Claude Code, Codex, Antigravity, Muk's own chat) starts here, then reads the
deliverable's `STATUS.md`.

## What the family shares

| Thing | Where | Rule |
|---|---|---|
| Who Muk is on camera, niches, voice | `data/brief/*.md` | read before ideas or captions |
| Footage, stills, renders | `data/projects/<date>-<slug>/`, `data/media/` | point at clips by path; never copy a clip twice |
| Reel styles | `uv run wonhee reel styles` (legend, explainer, scrapbook, series, list, lecture) | start from a style before writing a new renderer |
| Looks, cards, layouts | `wonhee/art/`, `wonhee/edit/`, `wonhee wrapped`, `wonhee slop`, `wonhee picmerge` | a look used twice becomes a `--set look=<preset>` or a node |
| Nodes and chains | `uv run wonhee node list`, `docs/TOOLS.md` | prefer a node over a one-off script |
| Drive | `scripts/drive_safe.py` | footage read-only, writes under `outputs/` only |
| Past results | `docs/postgame/` | what worked; reuse the winners' structure |

Past deliverables to borrow from: `data/projects/*/STATUS.md` (each says how to re-render it).

## How a deliverable runs

1. New task: make `data/projects/<date>-<slug>/STATUS.md` (what, sources, current version, outputs,
   how to re-render). Existing one: read its `STATUS.md` first.
2. Formats: reels and stories 9:16, feed posts and carousels about 4:5, text kept clear of
   Instagram's UI.
3. Every visual result: a preview to watch and the full file, both attached to the task.
4. Update `STATUS.md` before you stop. Code changes go on a branch with `uv run pytest` passing
   (AGENTS.md › Shared work).

## Fixed

- **Muk publishes.** No `wonhee publish`, no `publish_muksite`, no posting.
- **Spend:** Wonhee's own model calls are capped (US$20 / month, US$1 per job) through automax;
  say the rough cost first if a step is expensive.
- **GPU:** take the shared lock (AGENTS.md).
