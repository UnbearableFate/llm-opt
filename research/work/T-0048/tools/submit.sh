#!/bin/bash
# usage: submit.sh SHA ARM ATTEMPT WALLTIME QUEUE   (runs on the Miyabi login node; submits one arm of E-0017)
set -euo pipefail
sha=$1; arm=$2; att=$3; wt=$4; q=$5
ws=/work/xg24i002/x10041/llm-opt
src=$ws/src/$sha
out=$ws/runs/e0017-${sha:0:12}
mkdir -p "$out/pbs"
cd "$src"
[ "$(git rev-parse HEAD)" = "$sha" ]
qsub -N "h02p1-$arm" -q "$q" -W group_list=xg24i002 -l select=1 -l walltime="$wt" -j oe -o "$out/pbs/$arm.$att.log" \
  -v "H02_ARM=$arm,H02_OUT=$out,H02_WORKSPACE=$ws,PHYSOPT_DATA_ROOT=$ws/data/4285c08cfa03,SR_ATTEMPT_ID=$att,SR_COMMIT=$sha" \
  "$src/ops/miyabi_h02_p1.pbs"
