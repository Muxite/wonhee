# Cull a day of photos

Written 2026-12-25 from the first real run: 60 raws, 21 kept, 7 gem, 2 top. The owner has not graded those picks yet, so
the method is tested as code, not as taste. Tool: `wonhee/photo_cull.py` (CPU only).

## Steps

1. `uv run --with rawpy python -m wonhee.photo_cull prep DAY WORK`. It develops the **full raw frame** (camera JPGs can
   be 16:9 crops of a 3:2 raw), measures sharpness, groups frames, and writes `WORK/group-NN.jpg` sheets and `groups.json`.
2. Look at every sheet, then at 100% crops of the contenders. Decide with the rules below.
3. Write `decisions.json`: `{"STEM": {"tier": "top|gem|keep|cut", "why": "one line"}}`, one entry for every raw.
4. `... check DAY decisions.json`, then `apply` (prints the plan), then `apply --go`. Cut files move to `pruned/`,
   gem and top are copies, and every top is also in `gem/`. Nothing is deleted. `undo DAY --go` puts it back.
5. Show the owner every group with the reason on each frame. Their changes are the labels for the next day.

## Rules, in order

1. **Judge the raw frame.** A tower cut off in the JPG may be whole in the raw.
2. **Only the same framing competes.** Groups come from structure that does not move, so a different ad on a screen
   does not split a burst, and a tall and a level shot of one place are two groups.
3. **Drop the soft twin.** Compare the sharpness number inside a group only, and confirm at 100%.
4. **Ask what this frame has that the others lack.** A clear subject beats a better screen. Whole screens beat cut ones.
   An extra object at the edge can be cropped off, but a cut subject cannot be restored. Drop blocked, blank or hazy frames.
5. **Keep a second frame of a group only if it is a different picture** (other colours, other subject).
6. **The winner still has to clear the bar**, set by what the owner kept and cut on earlier days. A group can end empty.
7. **Gem** = worth ten minutes of editing (about 1 in 10). **Top** = the best of the gems (about 1 in 30). AI top is a
   proposal: the owner's own top folder is only ever filled by the owner.

## Limits

- Overlap 0.70 was tuned on one day of city shots. Night frames with little fixed structure may stay ungrouped.
- The sharpness number cannot tell a shaken frame from a deliberate pan or a lens-off abstract. Look before cutting.
