# Taste memory: what Wonhee knows about how Muk wants work done

| File | What | Who writes it |
|---|---|---|
| [MUK.md](MUK.md) | the principle (aligned beats smart), pre-flight checklist, corrections | hand-written; outranks the rest |
| [LEARNED.md](LEARNED.md) | shorthand, revisions he repeats (counts, quotes), quality bar, techniques, failure modes, reviewer checks | `wonhee history distill` (analyst model) from mined digests |
| [GOLDEN.md](GOLDEN.md) | published pieces that set the bar per format, with must-haves | hand-written when Muk posts a winner |
| [TRAITS.md](TRAITS.md) | 34 engagement traits in five jobs (setup, hook, joke, closer, comment engine), known stacks, idea-card checklist, conflicts with MUK.md | hand-written from Muse's analyses (AUT-169); `wonhee ideate` loads it |
| [PLANE.md](PLANE.md) | the withheld-payoff theory behind the plane skit: recipe, loop economics, failure modes, diagnostics | hand-written, same source |
| [../playbooks/storyboard.md](../playbooks/storyboard.md) | the method for any piece: relationship → storyboard → build, clarify before dispatch, half-second hook | hand-written from Muk's words |
| [../audience/README.md](../audience/README.md) + `AUDIENCE.md` (private, jifan) | the viewer: who watches (measured), the fear map, what reads a post first (classifiers, test audience, the 0.5 s / 2.5 s human), the persona panel, the `audience` block | hand-written; AUDIENCE.md §1 updated from every PGA |
| [../playbooks/](../playbooks/) | per-format how-to (e.g. [codesweat.md](../playbooks/codesweat.md)) | hand-written, from the goldens |

**Load order for any content task:** MUK.md → storyboard.md → LEARNED.md §2 and §6 → TRAITS.md (ideas, briefs, reviews; PLANE.md for static/loop reels) → docs/audience (ideas, briefs, captions, reviews) → the format playbook → the golden → `STATUS.md`.

## The miner

`wonhee history` (CLI and MCP `history`; code `wonhee/history.py`):

- `show --grep REGEX`: pull up Muk's past words (Claude Code transcripts of Wonhee chats + his Paperclip comments),
  each with what the agent had just shown him. Use it before asking Muk something he may already have answered.
- `mine`: new turns, in chunks, to a cheap model (`claude-haiku-5.5` via the automax gateway) for structured digests
  (`data/history/digests/`; state in `data/history/state.json`, so only new turns cost money).
- `distill`: every digest + MUK.md + the previous LEARNED.md to the analyst (`claude-opus-5.5`), which rewrites
  LEARNED.md and lists what changed (`data/history/last_changes.json`).

Spend per run is capped (`--max-usd`, default US$1); `--dry-run` prints the estimate. First run (2026-12-06):
296 turns → 8 digests (US$0.28), distill US$0.36.

**Weekly refresh:** `deploy/systemd/wonhee-taste.timer` runs `scripts/taste-refresh.sh --commit` on Mondays at 07:00.
That mines new turns, re-distils when there was anything new, and commits only LEARNED.md locally ("refresh learned
taste"; no push). Read the commit diff to see what changed in Muk's asks that week. Install (once, by Muk):
`cp deploy/systemd/wonhee-taste.{service,timer} ~/.config/systemd/user/ && systemctl --user daemon-reload &&
systemctl --user enable --now wonhee-taste.timer`. Without `--commit` the script leaves the diff for review.
