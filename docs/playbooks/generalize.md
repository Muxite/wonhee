# Generalize a one-off script into a Wonhee feature

Written 2026-12-25 from the first real run (parent AUT-460). Principle:
[AGENTS.md › When to make a node](../../AGENTS.md#when-to-make-a-node-muk-2026-12-13). This page is the how.

**Result:** photo stack (AUT-462) passed in 1 round, 13.5 min. Diagram placement (AUT-463) 2 rounds, 16.5 min. Two
pieces salvaged from the poster kit (AUT-469), 2 rounds. The poster kit (AUT-461: three maker rounds; AUT-468: three
more) ran over two hours and was dropped. AUT-461 lacked the list below; AUT-468 had it and was still dropped, so
the list helps but is not shown to be enough alone.

Do it when a second job needs what a one-off script already does. Never for a look the owner called not good enough.
Lossless rule: the feature matches the script on its own job, in every way you can measure, or you drop it and say why.

## Order of work

1. **Toolbox check first.** `wonhee node list`, `wonhee node usage`, [TOOLS.md](../TOOLS.md), grep the engine. Name what
   you will reuse and why you do not extend a neighbour. (The poster job found its cutout cache only in round 3.)
2. **Measure the original, and put it in the task text before the start.** Run a script on the original output;
   write down positions, sizes, colours, timings per element, a tolerance for each, and a measuring script that
   prints reference, result and verdict in one table and runs from the folder it is called in. Add the limits
   (memory cap, test clips of a few seconds, which tests) and the round limit. A running agent does not read later
   comments: three limit notes in a row were missed. "Looks close" is not a number: the poster rounds argued about
   values already in the project's README.
3. **DESIGN.md row first** (status `approved`): contract, flags, which script it replaces, the number that proves it.
4. **Engine in `wonhee/edit/` or `analyze/`, then CLI and MCP twin.** First gate: a Wonhee command on the branch
   (`uv run wonhee ...`), no project script. A renamed project script is not a feature (the last pass of AUT-468).
5. **Lossless comparison** against the original with the measuring script (`wonhee breakdown new.mp4 --golden old.mp4`
   for a reel; watch `compare.mp4`). Peak memory goes in the same table.
6. **The reviewer runs the command and measures again** on its own render. A maker's `compare.md` is not a
   measurement and a disclosed gap is still a gap (the first poster review said "ship it" on a poster with no person).
7. **A second, unrelated input**, same spec format, no code change (photo stack: a second photo set; diagram
   placer: a new 14-box diagram, then a 400-box stress spec). A wrong value is either a spec value or a code fault;
   name which. This turns a script into a feature.
8. **Own tests** with synthetic fixtures, test names that say what they cover.
9. **Land it as part of the job, after the final approval, not before.** Rebase, targeted tests, fast-forward, push;
   check `git log main` shows the commit. Approved but only on its branch is not done. A change request ending
   "and land" is not a licence to merge. Name who lands it in the task text.
10. **Retire the script:** state in the DESIGN row and the project `STATUS.md` which scripts it replaces (do not
    delete data). Add a TOOLS.md row in plain words people would type.
11. **Drop after three rounds.** The last round is a hard stop; name only the pieces that pass alone with their own tests.

## Memory

- The birefnet-lite cutout peaks at about 2.7 GB on CPU whatever the photo size (4.5 GB for full `birefnet`): the model
  runs in strips of rows (`edit/onnx_strips.py`; 7 to 11 GB before, same pixels). `capped 4` is enough, and one process can
  do a whole set, one photo after another. `compose` caches it (`cached_mask_fn`); a hit costs about 0.2 GB.
- A cap kill means fix the memory use. Never raise the cap: `capped` also reserves N GB with the RAM governor, which
  stopped a shared model service for 3 min on a 14 GB reservation.

## Public repo

No names of people, private paths, photos or logos; synthetic fixtures; no co-author trailer. Log what really
happens in the project `STATUS.md` (tried, broke, how long): the next revision comes from there.
