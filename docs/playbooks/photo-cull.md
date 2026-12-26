# Cull a day of photos

Written 2026-12-25, rewritten 2026-12-26 after the owner's review of the method. Tool: `wonhee/photo_cull.py` and its
page `wonhee/photo_cull_page.html`. CPU only.

## Steps

1. `uv run --with rawpy python -m wonhee.photo_cull prep DAY WORK`. Previews of the whole sensor frame (a camera JPG can
   be a 16:9 crop of its 3:2 raw), sharpness, the camera clock lined up with the phone's, scenes and sets. A stopped run
   carries on where it was.
2. `screen WORK --with claude,codex:gpt-6-luna` asks two models on plans the owner already pays for two questions: is
   it a receipt or accident, is it one person. A flag counts when both agree. If only one says so it becomes "have a look".
3. Look at every set yourself, then write `WORK/decisions.json` with the rules below: `{"STEM": {"tier": "top|gem|keep|cut",
   "why": "one line"}}` for every photo.
4. `page WORK WORK/decisions.json`. Give the owner `WORK/page`: it opens from disk, or publish it as a private artifact that
   declares `db` (collections `picks` and `checked`), and picks save as they go. Without `db` there is "Copy my picks".
5. `merge DAY WORK/decisions.json picks.json`. The owner wins. Every pick is also logged in `DAY/_picks.jsonl` with the
   photos it was up against, for learning later.
6. `check`, then `apply DAY WORK/decisions.json` (prints the plan), then `--go`. Cut files move to `pruned/`, gem and top are
   copies, every top is also in `gem/`, nothing is deleted. After more picks run it again. `undo DAY --go` restores the day.
7. `labels WORK WORK/decisions.json out.jsonl` writes one line per photo (path, group, outcome, reason, who said it).

## Rules

1. **No quota.** Gem is a bit critical, top is very critical, and neither is a share of the day. Cut as much as you can.
2. **A group can end with no winner.** On a day the owner had pruned himself, 13 of 21 same-framing groups kept nothing.
3. **Only the same framing competes.** A different ad on a screen does not split a burst. A tall and a level shot of one
   place are two sets of one scene.
4. **A photo does not need a subject.** Wide, whole-frame, pattern, sky and wallpaper pictures count. Never write "no
   focal point" as a reason to cut.
5. **Photos clearly of one person are cut**, and so are notes and receipts.
6. **Judge the raw frame** (a camera raw and its JPG are one photo: review and edit the raw, never the JPG), drop the soft twin (compare sharpness inside a set only), prefer whole screens to cut ones.
7. **Do not let a model judge taste.** A classifier trained on 2,281 of the owner's own decisions reached an AUC of 0.65 on
   days it had not seen. Cutting its lowest fifth would have lost 1 gem in 10. So models flag, an agent proposes, the owner
   decides. The owner's own top folder is only ever filled by the owner.

## Measured

On a laptop with 16 threads, CPU only, two real days (145 and 172 photos, camera and phone mixed):

- **Groups against the owner's own pruning** (172 photos he had already cut to 40): 21 same-framing sets holding 56 photos.
  He kept none in 13, one in 7, two in 1. So at most one winner per set held in 20 of 21.
- **Phone raws:** some `.dng` files are JPEGs under a raw name; `prep` lists them and treats them as JPEGs. Some real ones
  open but LibRaw can't decode them, so the embedded JPEG is used. A photo nothing can read is left out and named, and the
  rest of the day goes on.
- **Speed:** first full `prep` 311 s for 145 photos, about 215 s per 100 (reading raws and measuring is most of it). Matching
  alone took 76 s for 145 and 112 s for 172. A second run reuses the previews.
- **Memory:** peak 1.8 GB on the full run, 1.6 GB for matching 172 photos.
- **Vision flags:** 347 photos in about 55 s per model. Both models flagged the same 16 one-person shots on the test day, and
  none of the 40 photos the owner had kept on the other. One model alone wrongly called two photos junk.

## Limits

- Matching cost grows with the square of the number of photos. For more than about 400, split the day.
- Overlap 0.70 (same framing) and 0.15 (same place) were set on two days of one city. Frames with little fixed structure,
  such as fog, sky or night streets, may stay on their own.
- The sharpness number cannot tell a shaken frame from a deliberate pan or a lens-off abstract. Look before cutting.
