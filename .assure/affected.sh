#!/usr/bin/env bash
# The tests a change can break, from the changed paths ($ASSURE_FILES, one per line): changed tests themselves,
# tests/test_<module>.py and tests/test_<module>_*.py for each changed module, and the CLI test whenever an entry
# point changed. Protected (.assure/**): the worker can't narrow its own selection. Prints nothing if none apply.
set -euo pipefail
declare -A pick=()
while IFS= read -r f; do
  [ -z "$f" ] && continue
  case "$f" in
    tests/test_*.py) [ -f "$f" ] && pick[$f]=1 ;;
    wonhee/cli.py|wonhee/mcp_server.py|wonhee/service.py) pick[tests/test_cli.py]=1 ;;
  esac
  if [[ "$f" == wonhee/*.py || "$f" == gauge/*.py ]]; then
    m=$(basename "$f" .py); d=$(basename "$(dirname "$f")")
    for t in "tests/test_$m.py" tests/test_"$m"_*.py "tests/test_$d.py" tests/test_"$d"_*.py; do
      [ -f "$t" ] && pick[$t]=1
    done
  fi
done <<< "${ASSURE_FILES:-}"
printf '%s\n' "${!pick[@]}" | sort
