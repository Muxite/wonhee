#!/usr/bin/env bash
# Weekly taste refresh (deploy/systemd/wonhee-taste.timer): mine Muk's new turns and re-distil LEARNED.md when there
# was anything new. Leaves the change uncommitted for review (`git diff docs/taste/LEARNED.md`); pass --commit to
# commit just that file. Spend: US$1 cap per step (usually ~US$0.05 mine + ~US$0.40 distil).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
out=$(uv run wonhee history mine --max-usd 1)
echo "$out"
# distil when this run mined something, or when digests are newer than LEARNED.md (a failed distil is retried)
if echo "$out" | grep -q "mined [1-9]" || [ -n "$(find data/history/digests -newer docs/taste/LEARNED.md -print -quit)" ]; then
  # the analyst writes ~16k tokens; the default 240 s call timeout cuts it off (12-15)
  WONHEE_LLM_TIMEOUT_S=900 uv run wonhee history distill --max-usd 1
  if [ "${1:-}" = "--commit" ] && ! git diff --quiet -- docs/taste/LEARNED.md; then
    git commit -m "refresh learned taste" -- docs/taste/LEARNED.md
  fi
fi
