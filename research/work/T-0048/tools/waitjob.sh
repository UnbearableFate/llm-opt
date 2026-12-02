#!/bin/bash
# usage: waitjob.sh JOBID...  ; prints a line when a job changes state; exits when all have finished (job_state F)
declare -A last
ids=("$@")
while true; do
  left=0
  for j in "${ids[@]}"; do
    s=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15 miyabi-g "o=\$(qstat -f $j 2>/dev/null); printf '%s\n' \"\$o\" | grep -q 'job_state' || o=\$(qstat -f -H $j 2>/dev/null); printf '%s\n' \"\$o\" | grep -E '^ +(job_state|Exit_status) ' | tr -s ' ' | tr '\n' ' '" 2>/dev/null)
    [ -n "$s" ] || { left=1; continue; }
    if [ "${last[$j]:-}" != "$s" ]; then echo "$(date -u +%FT%TZ) $j: $s"; last[$j]=$s; fi
    case "$s" in *"job_state = F"*|*"job_state = X"*) ;; *) left=1;; esac
  done
  [ $left = 0 ] && exit 0
  sleep 45
done
