# Task family: Wonhee content

Reels, stories, feed posts, carousels and photo sets for Muk's Instagram (and muksite, which Muk
publishes himself). Every Paperclip task in the `Wonhee` project is one deliverable in this
family. Any agent (Claude Code, Codex, Antigravity, Muk's own chat) starts here, then reads the
deliverable's `STATUS.md`.

## Read first: taste memory (every task, every agent)

Muk's rule: "it isnt about being the smartest agent its about being the most aligned". Before planning, making or
reviewing anything, read [docs/taste/MUK.md](../taste/MUK.md) (principle + pre-flight), the method in
[docs/playbooks/storyboard.md](../playbooks/storyboard.md) (relationship → storyboard → build), [LEARNED.md](../taste/LEARNED.md)
§2 and §6 (what he keeps asking for, reviewer checks), the format's playbook in [docs/playbooks/](../playbooks/) and its
golden in [GOLDEN.md](../taste/GOLDEN.md). For an idea, a brief or a "why did it work" question, also read
[TRAITS.md](../taste/TRAITS.md) (34 engagement traits, five jobs, known stacks) and, for any static or loop reel,
[PLANE.md](../taste/PLANE.md) (the withheld payoff). Name the trait stack before building. For the viewer side, read [docs/audience/README.md](../audience/README.md) (the reader stack,
the persona panel, the `audience` block) and, on jifan, `docs/audience/AUDIENCE.md` (who watches, what they fear): name the
segment, the fear and the signal the piece is built to win. Unsure whether he already answered something? `uv run wonhee history show
--grep <word>` pulls up his past messages before you ask him.

## What the family shares

| Thing | Where | Rule |
|---|---|---|
| Who Muk is on camera, niches, voice | `data/brief/*.md` | read before ideas or captions |
| Footage, stills, renders | `data/projects/<date>-<slug>/`, `data/media/` | point at clips by path; never copy a clip twice |
| Reel styles | `uv run wonhee reel styles` (legend, explainer, scrapbook, series, list, lecture) | start from a style before writing a new renderer |
| Looks, cards, layouts | `wonhee/art/`, `wonhee/edit/`, `wonhee wrapped`, `wonhee board` (board/collage carousels in four looks: [playbook](../playbooks/board.md)), `wonhee slop`, `wonhee picmerge`, `wonhee recolor` (palette regrade + palette-pull reel, the "Huedini" format: [recolor.md](../production/recolor.md)) | a look used twice becomes a `--set look=<preset>` or a node |
| Nodes and chains | `uv run wonhee node list`, `docs/TOOLS.md` | prefer a node over a one-off script |
| Drive | `scripts/drive_safe.py` | footage read-only; the maker never pushes drafts, the lead pushes the version that passed review |
| Trend / beat-cut reels | `uv run wonhee cut beats spec.json` ([footage.md › Beat cuts](../production/footage.md#beat-cuts-trend-reels)) | one continuous music bed, dips, inserts, per-shot fx, an `events.jpg` for review |
| Past results | `docs/postgame/` | what worked; reuse the winners' structure |
| Series receipts | Drive `docs/reports/local-models/GAINS.md` (x-factors ledger), `content/series/<series>/day-NN/` logs | a series episode (`stage/<series>/SERIES.md`) shows only logged numbers; banked improvements are revealed one per episode; each episode brief names a save reason and an explicit comment trigger (saves+shares beat comments ~10x on Muk's reels) |

Past deliverables to borrow from: `data/projects/*/STATUS.md` (each says how to re-render it).

## Reuse: shared taste, a node toolbox, bespoke edits

Every reel reuses the shared taste (goldens, TRAITS, PLANE, LEARNED, the PGAs) and the node toolbox. The reel and its
edit stay bespoke. When to call a node, prototype with a script, or turn a script into a node is in
[AGENTS.md › When to make a node](../../AGENTS.md#when-to-make-a-node-muk-2026-12-13). In short: nodes are a cache of
features that recur; a generalist node must be lossless (better than or equal to the bespoke version in every way);
a topic with several reels gets its own toolkit; never generalise an approach Muk called insufficient.

## The team (Paperclip, automax D-019)

| Agent | Does | Limit |
|---|---|---|
| `wonhee-lead` | reports to Muk; keeps the content library (a private library of releases, projects and reusable assets) and plans from it; splits a content project into one task per deliverable, orders the queue by deadline (one active deliverable per project), routes review, daily status | 1 run |
| `wonhee-maker` | (Sonnet) makes every format, one task per session, in its own git worktree (`~/projects/wonhee-wt/pc/`; `data/`, `.env`, `creator.yaml` are symlinks to the main checkout) | 2 runs |
| `wonhee-reviewer` | reviews every format against its golden, replies `pass` or `fix` with timestamped notes | 1 run |
| `wonhee-ideas` | (Sonnet) the idea room: one idea card per idea in the **Wonhee ideas** project; Muk says make / park / sharpen; weekly batch of at most 5 | 1 run |

Hand-offs are assignments: maker → `wonhee-lead` (status `todo`, preview + file attached) → reviewer →
`wonhee-lead` → Muk (`ready-to-publish`) or back to the maker on `fix`. A content project goes to `wonhee-lead`.

## How a deliverable runs (the fast loop)

1. New task: make `data/projects/<date>-<slug>/STATUS.md` (what, sources, current version, outputs,
   how to re-render) with three extra blocks: **Golden** (which GOLDEN.md row you are matching, or "none: new
   format"), **Must-haves** (from the playbook, as a checklist) and **Muk said** (his verbatim words from the brief and
   every later comment, newest last; things he removed marked `removed:`). Existing one: read its `STATUS.md` first.
1a. Storyboard before build ([storyboard.md](../playbooks/storyboard.md)): put the brief's `Relationship:` and
   `Scene:` lines (or the script beats) and the half-second hook in `STATUS.md`. If the brief has no Muk-approved
   scene for a new concept, write it, comment it on the task with a still, and stop until the lead or Muk OKs it.
   Simulated software: build only what the camera sees; size sample data to screen time.
1b. Draft fast, in the medium it lives in: a photo or carousel can be judged from a still; anything that moves is
   judged from a rendered clip (a short or low-res render is fine, a still is not). Compare it with the golden
   (`uv run wonhee breakdown draft.mp4 --golden golden.mp4 [--layout codesweat] -o outputs/vN/compare.md`, which also
   writes `compare.mp4`, both in sync), watch it with sound, and tick the must-haves and every "Muk said" line. Fix
   every `fail` row, or say in the hand-off comment why it does not apply.
   A missing must-have means rebuild, not polish. Attach `compare.md` and `compare.mp4` with the deliverable.
   The golden and the shared taste (TRAITS, PLANE, LEARNED, the PGAs) are reused on every piece; the edit itself is
   bespoke to the idea, never a re-skin of the golden.
2. Formats: reels and stories 9:16, feed posts and carousels about 4:5, text kept clear of
   Instagram's UI.
3. Every visual result: a preview to watch and the full file, both attached to the task.
4. Update `STATUS.md` before you stop. Code changes go on the task's worktree branch with `uv run pytest`
   passing, then fast-forward to `main` (AGENTS.md › Shared work). Never touch another task's project folder.
4a. **Listen and look before hand-off.** Numbers (SSIM, LUFS) are not a check of what a viewer gets. Run
   `uv run wonhee cut listen <file>`: it fails on a repeated audio slice (a looped chunk sounds like a skipping
   record) and lists speech in the music bed. Fix every fail. On a beat-cut reel attach `events.jpg`.
4b. **Push back with evidence.** If the brief or a comment contradicts the footage (it names a clip that does not
   show what it says, or the footage already has what it asks you to fetch elsewhere), write `Conflict: brief says
   X; footage shows Y` with a frame attached, and do what the footage and Muk's own words support. Don't silently
   follow an instruction you have evidence against (AUT-261: a wrong "use the trend clip" cost v2-v4).
5. Done, in this order:
   1. Re-read the task's comments posted since your run started; a new comment from Muk is part of this round.
   2. Post the hand-off comment (`POST …/issues/{id}/comments`, check for 201): what changed, the local
      `outputs/vN` path, the listen result, any `Conflict:` lines. Attach preview + blank.
   3. **Last call of the run**, separately. A task labelled `flow:wonhee.deliverable` (made by `flow start`,
      automax D-054): set its status `done`; Paperclip itself sends it to the reviewer, then to approval, and back
      to you on a `fix` (do not assign it to anyone). Any other task: assign it to `wonhee-lead`, status `todo`. A
      comment sent in the same PATCH can be lost (it was, twice, on AUT-261), so post it first.
   Don't push drafts to Drive: the reviewer pushes the version it passes (flow tasks), or the lead (other tasks). On a `fix`, the same task comes back
   with the reviewer's notes; first `git -C <worktree> rebase main` so tools added since you started are there.

## Fixed

- **Muk publishes.** No `wonhee publish`, no `publish_muksite`, no posting.
- **Spend:** Wonhee's own model calls are capped (US$20 / month, US$1 per job) through automax;
  say the rough cost first if a step is expensive.
- **GPU:** take the shared lock (AGENTS.md).
