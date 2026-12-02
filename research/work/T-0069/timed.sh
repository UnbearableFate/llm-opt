#!/usr/bin/env bash
set -euo pipefail

case "$1" in
  run) root=$3; label=$2 ;;
  analyze) root=$2; label=analysis ;;
  *) exit 2 ;;
esac

status=0
/usr/bin/time -q -f 'wall_seconds=%e\nuser_seconds=%U\nsystem_seconds=%S' \
  -o "$root/$label.time" bash research/work/T-0069/local.sh "$@" \
  >"$root/$label.log" 2>&1 || status=$?
printf 'exit_status=%s\n' "$status" >>"$root/$label.time"
exit "$status"
