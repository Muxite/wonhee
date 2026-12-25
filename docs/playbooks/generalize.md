# Generalize a one-off script into a Wonhee feature

Written 2026-12-25 from the first real run of this job (parent AUT-460: poster kit, photo stack, diagram placement,
two poster pieces), not from theory. Its sources are the run log and the task threads of that day. The
principle: [AGENTS.md › When to make a node](../../AGENTS.md#when-to-make-a-node-muk-2026-12-13). This page is the how.

**Result of the first run:** photo stack (AUT-462) passed in one round, 13.5 min. Diagram placement (AUT-463) passed
in two rounds, 16.5 min. Two pieces salvaged from the poster kit (AUT-469) passed in two rounds. The poster kit
(AUT-461, AUT-468) ran over two hours (AUT-461 three maker rounds, then AUT-468 three more maker runs) and was dropped. What separated them is the list below.

## 1. When to do it

Do it when a second piece of work needs something a one-off script already does, or when the owner asks for it.
Do not do it for a look that the owner called not good enough (AGENTS.md: never generalise something insufficient).
The test is the **lossless rule**: the feature must match the script on the job the script was written for, in
every way you can measure. If it cannot, drop the job, and say why. Dropping is a result, not a failure.

## 2. Before the job starts: put this in the task text

AUT-461 had none of this and spent three rounds arguing about it. The photo stack had all of it and took one round. AUT-468 did have numbers, tolerances and a measuring script in its text and was still dropped, so this list helps but this run does not show it is enough alone.
A running agent does not reliably read comments posted later (three limit notes in a row missed a run by under
2.5 minutes), so **everything below goes in the task text, before the first run, never as a late note.**

1. **Measured reference numbers.** Run a script on the original output and write down what it prints: positions,
   sizes, colours, densities, timings, per element. "Looks close" is not a number. The poster rounds spent
   their budget on size, colour and tone values that were already written in the project's own README.
2. **A tolerance** for each number, and a **measuring script** that prints reference, result and the verdict in one
   table. It must run from the folder it is called in (the first one always imported the main checkout and
   measured the wrong code). The maker and the reviewer both run it.
3. **The first gate is a Wonhee command on the branch**, with no project script in the way. If the feature cannot
   be called as `uv run wonhee ...` (or an engine function with a test) on the branch, it is not a feature yet.
   The poster pass 1 passed through a project script and never exercised the template.
4. **Existing functions, checked and named.** List what you looked at (`wonhee node list`, `wonhee node usage`,
   [TOOLS.md](../TOOLS.md), `grep` the engine) and what you will reuse. Say why you do not extend a neighbour
   (the photo stack reused the sharpness measure from `footage.py` and gave a reason for not extending
   montage or board). The poster job found its cutout cache (`edit/composite/matte.py`) only in round 3.
5. **Limits:** a memory cap (the repo-external `capped` script; see §5), CPU or GPU, test clips of a few seconds,
   which tests to run, which paths are private. Say it once, here.
6. **A round limit.** Three rounds, then drop. The last round is a hard stop: the reviewer says "dropped" and the
   task closes. Name what is salvaged (pieces that pass on their own with their own tests) and nothing else.
7. **Who lands it and when** (see §6).
8. **Public repo rules:** no names of people, no private paths, no photos or logos; synthetic fixtures; no
   co-author trailer. The poster commits carried the trailer and a docstring naming the machine and project,
   and would have had to be rewritten before any push.

## 3. The steps

1. **Read the original, then measure it.** Read the script for its numbers (they are usually in constants at the
   top); run the measuring script on its output. Write the table into the project's `STATUS.md`.
2. **Toolbox check.** Search first; call existing tools so the use is logged. Extend a module; do not add a parallel one.
3. **DESIGN.md row first**, status `approved`, with the contract, ports or flags, what the script it replaces is
   called, and the number that proves it. Tests come from that text.
4. **Build the engine** in `wonhee/edit/` or `wonhee/analyze/` (no DB), then the CLI action and MCP twin
   ([adding a node](../../AGENTS.md#adding-a-node-checklist) where it applies). A node only if the work recurs across reels.
5. **Gate 1: the command, on the branch.** Run it on a few-second clip. Print the table. Do not touch the project script.
6. **Lossless comparison.** Re-render the original reel from a spec built out of the script's own table, and compare
   with the measuring script (`wonhee breakdown new.mp4 --golden old.mp4` for a reel, then watch `compare.mp4`).
   Peak memory goes in the same table.
7. **Second, unrelated input.** The same spec format with different photos, clips or entities and **no code
   change.** The photo stack was run on a second photo set; the diagram placer on a new 14-box diagram and then a
   400-box stress spec. If a value is wrong for the second input, decide: a spec value (fine) or a code fault
   (a fix). Name which. This step is what turns a script into a feature.
8. **Own tests**, synthetic fixtures, naming the new code. A reviewer's "tested" is only true if a test name says so.
9. **Review.** The reviewer runs the command **and measures again**, itself, on its own render. A maker's
   `compare.md` is not a measurement. A gap the maker disclosed is still a gap. The first poster review said
   "ship it" on a poster with no person in it.
10. **Retire the script**: in the DESIGN row and the project `STATUS.md`, state which one-off scripts the feature
    replaces. Do not delete the project's files (data is not in git); say they are replaced.
11. **Land.** After the final approval (§6). Then TOOLS.md row, `STATUS.md`, and the log.

## 4. What went wrong the first time (so you do not repeat it)

| What happened | Cost | Rule |
|---|---|---|
| Acceptance by eye: three rounds with no position or size measured; dots at 7 px instead of 4 that nobody saw | rounds 1 to 3 of the poster | §2 items 1 and 2 |
| The reviewer approved a poster with no person in it, working from a disclosed gap | a round | §3 step 9 |
| Settings argued about that were in `source/README.md` | a round | read the reference and list its numbers first |
| Cutout cache existed and was not used until round 3; peak memory 7.7 GB fell to 0.3 GB | a round (the outage came from the 14 GB cap reservation, next row; the missing cache is why the render needed that much memory) | §2 item 4 |
| Cap raised from 6 to 10 to 14 GB in 28 s after a cap kill; the 14 GB reservation made the governor stop a shared model service for 3 min | an incident | a cap kill means fix the memory use, never raise the cap (§5) |
| Limits and corrections posted as comments during a run were not read | two more 14 GB renders | §2: text before the start |
| A one-off project script got renamed into the repo as the "feature", so it still only built one job | wasted pass | gate 1 is a Wonhee command (§2 item 3) |
| Code pushed to `main` before the final approval ("change request ends with and land") | last version of two commits never reviewed | §6 |
| Approved code was not merged: the task closed and nothing woke the maker | a landing task | §6 |
| A drop note posted during a run was missed; the maker did a full extra pass | 17 min | round limit and drop go in the text (§2 item 6) |
| Poster pass tuned dither settings on a crop that did not have the original's gradient | rounds | when a number cannot be matched with the settings, find the cause (here: the plate was placed at the wrong aspect and offset) before tuning more |

## 5. Memory

- The birefnet-lite cutout peaks at **about 7.7 GB on CPU, whatever the photo size** (measured on a 1100 x 1100
  crop, AUT-468; ORT arena off and single thread only got it to 6.75 GB). Run it **once per photo, alone, under
  `capped 9`, with at least 15 GB available**, and reuse the cached cutout afterwards (a hit is about 0.2 GB).
  `compose` now does this by itself (`cached_mask_fn`).
- Everything else: test clips of a few seconds, one heavy command at a time, under `capped N` (in the automax
  repo, `scripts/capped`; give the full path, a bare name is not on the repo's path).
  A cap kill means **fix the memory use**. Do not raise the cap: `capped` also reserves N GB with the RAM governor,
  which can unload a shared model service to make room.
- Put the peak memory of every heavy step in the acceptance table.

## 6. Landing

- Code lands **after the last approval, not before.** A change request that ends "and land" is not a licence to
  merge: wait for the approval of the final version.
- A task that is approved but whose commit is only on its branch is not done. Name who lands it in the task text
  (rebase, targeted tests, fast-forward, push) and check `git log main` shows the commit.
- Salvage after a drop: only pieces that pass alone, each with its own test (AUT-469: page-literal layout and the
  cached cutout; the dither layer, dot title and logo mask stayed out).

## 7. Faults that need a change outside this repo

Proposals only. Nothing here changes a flow, role file or service. They are for the people who own them:

- Review stages should be cleared when an approver asks for changes, so new work gets a code review again.
- A "rejected, stop" outcome that closes the task and wakes nobody but the owner or lead.
- The hand-off comment names the last comment read; the next stage bounces it if a newer one exists.
- The reviewer role covers measured compares for stills and tool work, not only video.
- A job must contain §2 items 1 to 3 or the lead does not file it; no `due` date unless the owner gave one.
- A ceiling in the `capped` script for agent jobs, and the governor's stop wait longer than the service's own stop limit.
- Chain jobs on the running slot, not on the approval of an unrelated job.
- A task closes only when its commit is on `main`.
- A run that ends with a successful result must not be labelled a login failure.

Log what really happens in the project's `STATUS.md` while you work (tried, broke, how long): the next revision of
this page comes from there.
