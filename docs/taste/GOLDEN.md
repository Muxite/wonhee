# Golden exemplars

A golden is a piece Muk published and stood behind. Every new deliverable in the same format is compared against
its golden **before** anyone shows it to Muk: the maker makes the side-by-side compare, the reviewer watches the golden
first and checks the format's must-haves. The golden is the bar for feel and quality, not a template: each reel and its
edit are bespoke; what carries over is the shared taste (TRAITS.md, PLANE.md, LEARNED.md, the PGAs). "Clean and on-brief" is not the bar; "as good as the golden" is.

Files live under `data/golden/<id>/` (gitignored, on jifan): `clean.mp4` (a link to the posted file), `frames.png`
(a reference strip, not a check), and whatever rebuilds it. Compare with
`uv run wonhee breakdown <your.mp4> --golden data/golden/<id>/clean.mp4 [--layout codesweat] -o <out.md>`: a measured
table plus `<out>.mp4`, the two playing side by side in sync. A still sheet is not a check for anything that moves.

| id | Piece | Format family | Why it is golden | Must-haves | Rebuild |
|---|---|---|---|---|---|
| G1 | ER diagram reel, "POV: designing database for app with 5 users (1 dev account)", posted 2026-11-30, cut H (14 s) | codesweat: something being built above, Muk typing furiously below | Muk's own benchmark for the family: "all tasks for this POV thing have failed to live up to the original ER diagram that i published" | [codesweat.md](../playbooks/codesweat.md) §1, M0-M8. G1 sets the bar for the format, not the tool: copy its feel, use the tool the caption's subject needs (§0) | `wonhee worksim` with `wonhee/edit/worksim/examples/chen_c.json`; timeline `data/golden/G1-er-diagram/timeline.json` |
| G2 | Plane skit, "can you reverse a linked list?", posted 2026-11-09 (1.64M views, 33K shares) | Static subversion: one locked shot, no reaction, built to loop | Wonhee's biggest hit; "simplicity wins, and the advanced editing wasn't needed. learn from this" | one shot, no effects; premise in the first second; the non-reaction is the payoff; first and last frame match | file is the likely posted cut (Muk: "we only posted no reaction (static)"; not confirmed by name): `data/plane/cells/final_two/1c_standup_linkedlist_static_loop_nocaption.mp4`, spec `cells/su_ll3/su_ll3.json`, renderer `data/plane/tools/render_skit.py` |
| G2 stack | Plane skit trait stack (see [PLANE.md](PLANE.md), [TRAITS.md](TRAITS.md)) | Static subversion | Plane/withheld payoff: **4 borrowed schema + 1 payoff debt + 3 viewer-completed punchline + 2 comment payoff + 16 deadpan non-reaction**. One retention engine (debt), no escalation. 1.64M views, 33K shares, 346 comments | jobs: setup 4, hook 1, joke 3, closer = the self-own caption (no separate 26), comment engine 2 (intent: 346 comments is a roleplay slot, not volume). Diagnostics in PLANE.md | |

Evidence for G1 being cut H: H was rendered 2026-11-30 01:19 UTC, Muk wrote "ok posted" at 01:38 with no render in
between, and his 2026-12-05 brief names "POV designing database for app with 5 users (1 dev account)".

**G1 measured profile** (`wonhee breakdown data/golden/G1-er-diagram/clean.mp4 --layout codesweat`, 2026-12-12): 14.0 s,
one shot; top moves in 96% of steps, p90 change 0.136, spread 17.3 of 36 cells, first 0.5 s 0.062; -9.5 LUFS,
-0.7 dBTP, 11.6 typing hits/s, no silence. Top curve `1233313131414233233425255550` (the closing zoom-out is the 5s at
the end). Drafts are measured against these numbers with `--golden`; see codesweat.md §2 step 5.

**Adding a golden.** When Muk posts a piece and it does well (or he says it is the bar), add a row: the posted file,
why it is golden in his words, and 3-8 must-haves a reviewer can check by watching. Remove a golden only when Muk says
it is no longer the bar.

**Known misses against G1** (2026-12-05, for calibration; sheet `data/golden/G1-er-diagram/vs-electron-bench.png`):
electron benchmark, OSI layer, memory leak budget, rust throttle and texture dupes are static dashboards. No cursor,
no editor chrome, no camera (M1-M3 missing). Each passed review at 8/10 or more. The UML reel (AUT-73) used the same
engine as G1 and is the only follow-up that meets M1-M3.

**Second miss** (2026-12-06): the five remakes all reused G1's diagram editor, so "3 Claude Max subscriptions" became
a UML build. Muk: "its the idea and the relationships that matter. instead the 3 agent one is still me making UML".
Match G1's feel (operated, camera, chrome, speed, sound) in the tool the caption's subject calls for (playbook §0, M0).
