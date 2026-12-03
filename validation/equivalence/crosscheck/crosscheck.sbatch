#!/bin/bash
#SBATCH -J bf-xcheck
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
#SBATCH -o bf-xcheck-%A_%a.out
# Cross-check one slice of an inject.py plan (see crosscheck.py): format and dispersion with sigpyproc, detection
# with Heimdall. Each array task handles PER_TASK bursts.
#
#   sbatch [site options] --array=0-<ntasks-1> --export=ALL,TRUTH=...,OUT=...,PY=...,HEIMDALL="..." crosscheck.sbatch
# Environment:
#   TRUTH     inject.py plan (truth.jsonl)
#   OUT       output directory; task k writes OUT/part_k.jsonl
#   PY        python with numpy, scipy and sigpyproc >= 2.0
#   HEIMDALL  command that runs Heimdall (e.g. a container wrapper followed by the binary); unset: no detection
#   PER_TASK  bursts per task (default 30)
#   TMP       scratch for the injected files (default /dev/shm; a RAM disk counts against --mem)
set -euo pipefail
: "${TRUTH:?set TRUTH}" "${OUT:?set OUT}" "${PY:?set PY}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$HERE/crosscheck.py" ] || HERE=$SLURM_SUBMIT_DIR
PER_TASK=${PER_TASK:-30}
TASK=${SLURM_ARRAY_TASK_ID:-0}
A=$((TASK * PER_TASK)); B=$((A + PER_TASK - 1))
W=${TMP:-/dev/shm}/bf_xcheck_${SLURM_JOB_ID}_$TASK
mkdir -p "$W" "$OUT"; trap 'rm -rf "$W"' EXIT
echo "task $TASK rows $A-$B on $(hostname -s); GPU ${CUDA_VISIBLE_DEVICES:-none}; heimdall: ${HEIMDALL:-none}"
rm -f "$OUT/part_$TASK.jsonl"
"$PY" "$HERE/crosscheck.py" run "$TRUTH" --ids "$A-$B" --tmp "$W" --out "$OUT/part_$TASK.jsonl" \
  ${HEIMDALL:+--heimdall "$HEIMDALL"}
