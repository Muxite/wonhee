# Status: wonhee

Updated 2026-12-24. At most 40 lines; edit it in the same commit as the work. This repo is public: no private plans here.

**Goal.** Make short-form video and posts with a toolkit whose steps are reused and checked ([VISION](docs/VISION.md)).

**State.**
- Feature freeze since 2026-12-18: no new module, command, MCP tool or node unless a reel posted that week needed it
  ([PROCESS §6](docs/PROCESS.md)).
- Newest feature on main: the b-roll index (`wonhee shots scan|describe|find|publish`).
- What is built, approved or proposed, area by area: the tables in [DESIGN.md](docs/DESIGN.md). Known drift: its drift register.

**Next step.** Rows marked `approved, not built` in DESIGN.md, only where the freeze allows them.

**Blockers.** None recorded here. Tasks and their blockers are on the task board.

**Where outputs live.** `data/` on the machine that made them (not in git). Finished work goes to the shared content folder.

**How to resume.** Read [AGENTS.md](AGENTS.md), then this page, then the DESIGN.md row for your area. Work in your own worktree on
a branch, and run `uv run pytest` before you commit.
