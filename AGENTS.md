# Working in wonhee (for agents and humans)

The README introduces wonhee; [docs/USAGE.md](docs/USAGE.md) covers how to use it. This page tells you where
code lives, how to change it safely, and the house rules. Read this first, then follow the links for the part
you are touching.

## Design first

wonhee is built to a written design, not documented after the fact:

- [docs/VISION.md](docs/VISION.md): what it's for. Only the owner changes it.
- [docs/DESIGN.md](docs/DESIGN.md): the contracts every area must meet, their status, and the drift register.
- [docs/PROCESS.md](docs/PROCESS.md): the S / M / L lanes, and the rule for telling whether the code or the design is
  wrong when they disagree.

Before you change behaviour, find the DESIGN.md section that governs it. A bug fix that restores the design is
S-lane: test, then code. New behaviour edits the design **first** (M), or gets a spec the owner approves (L). If you
find drift you can't fix now, add a row to DESIGN.md › Drift.

**Feature freeze (2026-12-18):** no new module, command, MCP tool or node unless a reel posted that week needed it
([PROCESS §6](docs/PROCESS.md)). Retired parts live in [archive/](archive/README.md), with how to restore them.

## How agents think here (Muk, 2026-12-15)

"avoid fluff, avoid being overly hedged, avoid being 'too nice'. speed demands performance. the sooner we raise problems
and key issues the better." The full stance is automax `agents/_company/STANCE.md`; in short:

- **Worst problem first**, in line 1 of any hand-off, review or plan. A problem seen and not said is your failure.
- **No fluff, no hedging, not too nice.** One clear claim; label a guess once (`guess:`); say a draft is weak when it is.
- **Think deep, then act.** Read between the lines (who it is for, what they fear, what they will do next), then ship
  the best move and let the result correct you.
- **Know the viewer.** Every piece names its segment, fear and target signal: [docs/audience/README.md](docs/audience/README.md).
- **Two terms, never mixed** (Muk, 2026-12-16): a **simulated viewer** is an agent pretending to be an audience member
  (off: Muk reviews); **computer vision** checks that we drew it right (overflow, safe zones, frames, hook timing; on).
- **Know your limits.** Models misread pixels, invent names and numbers, lag the culture and drift to safe, generic
  output. Measure, check pixels, pull fresh examples, and route the step to a tool that can see or measure it.
- **Don't let features die.** Before building, check whether Wonhee already has it (`wonhee node usage`, TOOLS.md,
  `docs/audience/README.md` § Revive). Extend and reconnect old capabilities (scout, inspire, ideate, larp, history,
  postgame) instead of writing a parallel one.

## Map

| Layer | Where | What it does |
|---|---|---|
| Entry points | `wonhee/cli.py`, `wonhee/mcp_server.py` | Thin. They parse args, open the DB, call `service`, and print. A user-facing action has both a CLI command and an MCP tool with the same capabilities (DESIGN contract 4) |
| Service | `wonhee/service.py` | One function per user-facing action (`audio`, `vibe`, `shots_search`, `node_run`, `chain_run`, …). They return text |
| Nodes | `wonhee/nodes/*.py`, registered in `nodes/registry.MODULES` | Typed steps: `Node(name, version, inputs, outputs, params, fn, doc, salt=, lane=)`. Chains wire them together. Results are cached by (node, version, inputs, params, salt) |
| Engines | `wonhee/edit/` (pixels, audio; `edit/viz/` draws pictures from data), `wonhee/analyze/` (speech, shots, embeddings), `wonhee/muksite.py` (portfolio upload) | Plain functions on files and arrays. They know nothing about the DB |
| Art library | `wonhee/art/` (`effects/`, `*kit.py`, `catalog.py`) | 200+ deterministic image effects, each `@effect(...)`-registered and auto-discovered, plus recipes, colour grades and the generated catalog. Not nodes. Run with `python -m wonhee.art`; see [docs/ART.md](docs/ART.md) |
| Creative workspace | `wonhee/creative.py`, `creative_worker.py`, `stagecraft.py`, `db/repo/creative.py` | Projects, ideas, memory, inbox/outbox and deliveries for the Telegram bridge. `BRIDGE_SHAPES` is the contract moeka reads: [bridge contract](docs/specs/2026-11-03-bridge-contract.md) |
| Store | `wonhee/db/` (`migrations/NNNN_*.sql`, `repo/`, `queries.py`) | SQLite in WAL mode. Blobs are content-addressed under `data/media/` |
| Warm workers | `wonhee/worker.py` | Long-lived process per lane. It keeps models loaded and runs detached chains from the `job` table |
| Profiler | `gauge/` (+ `profiling/`) | Runs any job in a container and measures CPU, RAM, VRAM and the GPU trace. See `docs/profiling/GUIDE.md` |
| Docs | `docs/VISION.md`, `docs/DESIGN.md`, `docs/PROCESS.md` (what and why, outranks code); `docs/specs` (area designs); `docs/ART.md` and `docs/art/` (the art library and its generated catalog); `docs/production/` (rules, numbers); `docs/profiling/`; `docs/plans` (disposable build plans) | Every number in them was measured on this box |

## Commands

```bash
uv sync --all-extras --group gpu    # the gpu group (torch, transformers, demucs) is optional: masks, isolation, shot search
uv run pytest                       # default: no network, no GPU (markers `live` and `gpu` are deselected)
uv run pytest -m gpu                # real CUDA models. Hold the GPU lock (below)
uv run wonhee node list             # every node with its ports
uv run wonhee worker status         # warm workers and the job queue
uv run python -m wonhee.art list    # the art effect library (add --family physics)
uv run gauge doctor                 # profiler prerequisites (add --mps for the MPS daemon)
```

## When to make a node (Muk, 2026-12-13)

> "You can think of the nodes as a cache… some features that we want to reuse and they're going to be reused often.
> … it needs to be almost lossless, meaning the generalist node for that kind of edit, or that kind of feature in a
> video, is not any worse than the prior specialist is for the bespoke portion… better or equal in every way."

Wonhee makes a small set of bespoke reels, not a factory. Each reel has its own joke, caption and edit. Nodes are
the cache of the features that do recur across reels: filters, editing styles, CV pieces such as keying and masks.

- **Lossless or not at all.** A generalist node replaces a bespoke script only if it is better than or equal to
  that script in every way on the reel the script was written for. Before you swap one in, re-render that reel
  with the node and compare the two in motion (`wonhee breakdown new.mp4 --golden old.mp4`, and watch
  `compare.mp4`). A generalist that loses quality is not done.
- **A topic with several reels gets a toolkit.** When Muk asks for several reels on one topic, build a set of
  nodes or engines for it, each with many features, that an agent can read, pick from and apply. The codesweat
  worksim scenes are the model.
- **A one-off feature is the agent's call.** It can write the generalist node first, or prototype with scripts in
  the project folder, look at the results and generalise later. Both are fine.
- **Never generalise something that is insufficient.** If Muk says an approach is not good enough (the keying is
  too rough, the rotoscoping misses, the edit is the wrong way to do it), drop it. Do not turn it into a node.
- **How to generalise a one-off:** [playbooks/generalize.md](docs/playbooks/generalize.md) (what the task text must
  contain before it starts, the steps, the lossless comparison, a second input, landing, and what went wrong the first time).
- **Check the toolbox first.** Before writing a script, look for an existing node (`wonhee node list`,
  `wonhee node usage`, [TOOLS.md](docs/TOOLS.md)) and call it, so the work shows up in the usage log. When a
  second reel needs a piece of a bespoke script, that piece becomes a node, if it is lossless.

## Adding a node (checklist)

0. Write its row (contract, ports, flags, status `approved`) in DESIGN.md, or in the area spec it links. Tests come from that text.
1. Write the engine function in `edit/` or `analyze/`, with no DB access, so it is easy to test.
2. Write the node in `nodes/<area>.py`:
   - It takes a params model with `extra="forbid"`.
   - It returns `{port: ref}`.
   - It calls `ctx.flag(CODE, msg)` for anything a reviewer should see.
3. `registry.register(Node(...))`:
   - Bump `version` whenever the output changes.
   - Put model names in `salt`.
   - Set `lane="cuda"` if it loads a GPU model. A live worker can then run it warm.
4. Append the module to `nodes/registry.MODULES` if it is new.
5. New flag codes or tables go in a new `db/migrations/NNNN_name.sql`. Never edit an applied migration.
6. If people or agents call it directly, add a `service` function plus its CLI and MCP twins.
7. Tests in `tests/test_<area>.py`:
   - Use the `conn`, `settings` and `tiny_video` fixtures (`tests/conftest.py`).
   - Use fakes from `tests/fakes.py`. Monkeypatch model modules (see `tests/test_shots.py`).
   - Anything that needs real CUDA gets `@pytest.mark.gpu`.
8. Set the design row to `built`, then update the README or `docs/production/` with how to use it.

## Shared work: projects, reuse, other agents

Several agents work here (Muk's own Claude Code chat, the Paperclip `wonhee` agent, others later). These rules
are how they share work without stepping on each other:

- **A post or video is a project folder**: `data/projects/<date>-<slug>/`, with a `STATUS.md` at the top (what it
  is, current version, where outputs and Drive copies are, how to change and re-render it). Read it first; update
  it before you stop. That is the handoff: any agent can pick a project up from its `STATUS.md` alone.
- **Reuse, don't copy**: footage and renders live once (in the project folder or `data/media/`); point at them.
  A one-off script that a second project needs becomes a Wonhee node or CLI command.
- **Code changes go on a branch** (a git worktree for a long task), with `uv run pytest` passing before they land on
  `main`, and an `assure run` verdict that is not `blocked` ([production/assurance.md](docs/production/assurance.md)).
  Never edit `.assure/` or other protected paths to make a run pass. Work on content (`data/`) happens in place.
- **Drive** only through `scripts/drive_safe.py` (rooted at Muk's `content` folder, footage read-only, writes only
  under `outputs/` or, with `push --new-project`, into a project folder that doesn't exist yet so its inputs and
  outputs sit together, or, with `push --day`, new `dayx_*` files into a `making-<y>/day-<NN>` folder; never overwrites or deletes; log in `data/logs/drive.log`).
  One exception: `wonhee shots publish` rewrites its own generated files in `content/broll/` through the mount.
- **Muk publishes.** Agents prepare files and stop; posting to Instagram or muksite is his.

## Big jobs: in batches, never the whole set at once

"make sure things work fast but you dont load everything all at once in 1 go" (Muk, 2026-12-26). Photo sets, stacks, long clips:

1. **Measure a small sample first:** 2 or 3 files, `~/projects/automax/scripts/capped 4 -- /usr/bin/time -v CMD`, read "Maximum
   resident set size". Full-size raws and layers count: 24 megapixels is 72 MB as 8-bit RGB, 288 MB as float32.
2. **Work through the set:** open one item, write its result, free it, next. A stack keeps a running result, or reads all
   photos one band of rows at a time; it never holds every frame. Video goes through a frame iterator or an ffmpeg pipe, never a list.
3. **Workers = the smallest of** cores / 2, items, and (free GB - 8) / peak GB of one item. Load a model once and share it.
4. **Make it resumable:** skip items whose output exists, so a stopped run costs one item.
5. A job stopped at its cap needs less memory, not a bigger cap.

## The GPU is shared: take the lock

Other agent sessions on this machine run timed GPU sweeps. Any GPU use counts, even a 5-second host smoke test. Before it:

```bash
~/projects/gpu-lock status                       # who holds it
~/projects/gpu-lock acquire "wonhee: <what>" --wait --ttl 1800   # prints a token
~/projects/gpu-lock release --token=<token>
~/projects/gpu-lock chat "wonhee: queued behind you"             # coordinate
```

`gauge run|sweep|corun` take the lock themselves. Never kill another session's GPU process.

## House rules

- **Measure before you claim.** Performance statements in docs cite a gauge run or a bench script. New GPU work gets a `wonhee.gpu` bench task (`wonhee/bench.py`) and a row in the experiment files under `profiling/sweeps/x/`.
- **Match the surrounding code:**
  - Module docstrings say why the module exists.
  - Comments explain decisions, not syntax.
  - Lines up to about 120 characters.
  - No new dependencies without a reason in the commit.
- **Commits:** a short lowercase summary in the existing style (`add …`, `fix …`), one topic per commit. Run `uv run pytest` before committing.
- **Save as you go.** Commit every working step on a branch. Push only what is fit for a public repo; say in the hand-off what
  stayed local. Chat is not a source of truth: decisions go in DESIGN.md and current state in [STATUS.md](STATUS.md) (at most
  40 lines), in the same commit as the work.
- **Data stays out of git.** `data/` (DB, media, models, gauge ledger and traces) is gitignored. Third-party media never goes in the repo.
- **Post-game analysis:** anything we publish gets a PGA within 7 days of its result ([docs/postgame/](docs/postgame/README.md), rule in PROCESS §5). Add the post to the registry when it ships.
- **Unknowns are `None`, never 0.** This holds both in gauge summaries and in node reports.

## Where to look when …

| You want to … | Read |
|---|---|
| find an existing tool before building one (download/grab a reel, analyse, grade, key, caption, art) | [docs/TOOLS.md](docs/TOOLS.md) |
| know what a run did, or why it failed | `wonhee show run <id>` / `wonhee chain show <id>`, then [Usage › Debugging](docs/USAGE.md#debugging-a-bad-result) |
| write a caption or plan a joke for a post | [docs/production/voice.md](docs/production/voice.md) (the owner's corrections; `wonhee voice check`), then a joke card (`wonhee joke new`) the owner OKs before any build. A new correction becomes a line in voice.md |
| decide what runs where, or how many at once | `docs/production/policies.md` |
| work as the Paperclip `wonhee operator` agent (automax) | [docs/OPERATOR.md](docs/OPERATOR.md) |
| turn a one-off script into a reusable feature | [docs/playbooks/generalize.md](docs/playbooks/generalize.md) |
| work on a reel, post, carousel or photo set (the Wonhee content task family) | [docs/families/content.md](docs/families/content.md) |
| pick the next thing to build | `docs/VISION.md` › Where it's going, then `docs/DESIGN.md` (rows `approved, not built`) and `docs/production/workers.md` › Build next |
| know who watches, what they fear, what reads a post first, or write and check a content card (`wonhee card check`) | [docs/audience/README.md](docs/audience/README.md) (+ private `AUDIENCE.md` on jifan) |
| judge an idea or say why a reel worked or did not (traits, five jobs, stacks, the plane theory) | [docs/taste/TRAITS.md](docs/taste/TRAITS.md), [docs/taste/PLANE.md](docs/taste/PLANE.md) |
| decide whether the code or the design is wrong | `docs/PROCESS.md` §2 |
| prove a change or a cut is done (checks first, a reviewer only for open questions) | [production/assurance.md](docs/production/assurance.md): `assure plan`, `assure run`, `wonhee assure timeline|export` |
| profile something | `docs/profiling/GUIDE.md`; experiments in `profiling/sweeps/x/` (run order: `profiling/sweeps/x/round2.sh`) |
| understand the GPU numbers | `docs/profiling/DATA_CARD.md`, `profiling/report/shared-gpu-node.html` |
| add or change an art effect | [docs/ART.md](docs/ART.md) (rules every effect meets), then `docs/art/<family>.md`; regenerate the index with `python -m wonhee.art.catalog` |
| change what moeka reads from wonhee | [bridge contract](docs/specs/2026-11-03-bridge-contract.md): add keys freely, but renaming or removing one bumps `CONTRACT_VERSION` |
| key a plain wall out of a clip | [Usage › Chroma key](docs/USAGE.md#chroma-key-no-real-green-screen-needed), `wonhee/edit/chroma.py` |
| make GitHub slop (repo card sets) as an agent | `.claude/skills/github-slop/SKILL.md` (steps: `wonhee slop pick`, write `script.json`, `wonhee slop render`) |
