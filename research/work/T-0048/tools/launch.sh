#!/bin/bash
# usage: launch.sh ARM WALLTIME MINUTES [QUEUE] [ATTEMPT_SUFFIX]  -- register (--seed 0, --commit $DESIGN), stage (claim), submit, record queued
# needs: a clean worktree (commit fetched outputs first); rl run register output must not be flagged; appends to $S/jobs.log (outside the worktree, so it stays clean); tools/jobs.log is the record of the first two jobs
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="${WORK:-${TMPDIR:-/tmp}}"   # generated stage scripts and steps go here
mkdir -p "$S"
RL=/home/yu/.claude/plugins/cache/smooth-research/smooth-research/0.8.0/bin/rl
DESIGN="${DESIGN:-2c5a77e1e16b96fb8590635ee2502c4af6b8bc37}"   # the sealed commit (E-0017@3)
arm=$1; wt=$2; min=$3; q=${4:-debug-g}; suf=${5:-a1}
cd "$HERE/../../../.."   # the worktree root
if [ -n "$(git status --porcelain)" ]; then echo "worktree dirty: commit first" >&2; exit 1; fi
out=$($RL run register --task T-0048 --request-id "T-0048-$arm-$suf" --arm "$arm" --seed 0 --minutes "$min" --resource miyabi --commit $DESIGN 2>&1)
echo "$out"
att=$(grep -o 'ATT-[0-9]*-[0-9]*' <<<"$out" | head -1)
[ -n "$att" ] || { echo "no attempt id" >&2; exit 1; }
if grep -q 'DEVIATES\|flag:' <<<"$out"; then echo "registration flagged: not staging/submitting $att" >&2; exit 3; fi
$RL compute steps --attempt "$att" > "$S/steps-$att.txt" 2>&1
python3 -I - "$S/steps-$att.txt" "$S/stage-$att.sh" <<'PY'
import sys
lines=open(sys.argv[1]).read().split("\n"); out=[]; on=False
for l in lines:
    if l.startswith("   set -eu"): on=True
    if on:
        if l.startswith("2. Submit"): break
        out.append(l[3:] if l.startswith("   ") else l)
open(sys.argv[2],"w").write("\n".join(out).rstrip()+"\n")
PY
bash -n "$S/stage-$att.sh"
ssh -o BatchMode=yes miyabi-g 'bash -s' < "$S/stage-$att.sh" 2>&1 | grep -v 'Updating files' | tail -2
job=$(ssh -o BatchMode=yes miyabi-g "bash -s -- $DESIGN $arm $att $wt $q" < "$HERE/submit.sh" 2>&1 | tail -1)
echo "submitted $arm $att $job"
$RL run record --attempt "$att" --state queued --source ssh-qsub --exec-kind hpc_job --exec-namespace opbs --exec-id "$job" --raw-state Q --note "qsub via ssh miyabi-g (RQ-0008); $q, walltime $wt, commit ${DESIGN:0:12}" 2>&1 | tail -1
echo "$arm $att $job $q $wt $(date -u +%FT%TZ)" >> "$S/jobs.log"
