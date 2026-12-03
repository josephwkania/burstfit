#!/bin/bash
#SBATCH -J bf-equiv
#SBATCH -c 40
#SBATCH --mem=80G
#SBATCH -t 6:00:00
#SBATCH -o bf-equiv-%A_%a.out
# Fit one slice of a test set with several BurstFit configurations, on the same node and from the same files.
#
#   cd validation/equivalence && sbatch [site options] --array=0-<ntasks-1> --export=ALL,... equivalence.sbatch
# Environment:
#   VALIDATION_DIR  validation/ (default: the parent of the directory sbatch was run from)
#   CONFIGS   file with one configuration per line (see configs.example): name mode python [VAR=VALUE ...]
#             mode is pipeline, exact or legacy, as in golden.sbatch
#   OUT       output directory; each configuration writes OUT/<name>/part_<task>.jsonl
#   PER_TASK  rows per array task (default 100)
#   and one of
#   BATCH     a run_batch.py CSV of real candidates. Its .fil files are copied to node-local storage first
#             unless STAGE=0.
#   TRUTH     an inject.py plan (truth.jsonl). The task's bursts are written to node-local storage, fitted and
#             deleted; OUT/made/part_<task>.jsonl records what was made. INJECT_PY runs inject.py (default:
#             the python of the first configuration).
#   TMP       node-local scratch (default $TMPDIR, else /tmp)
set -euo pipefail
V=${VALIDATION_DIR:-$(dirname "$SLURM_SUBMIT_DIR")}
[ -f "$V/run_batch.py" ] || { echo "VALIDATION_DIR ($V) is not the validation directory" >&2; exit 2; }
: "${CONFIGS:?set CONFIGS}" "${OUT:?set OUT}"
PER_TASK=${PER_TASK:-100}
TASK=${SLURM_ARRAY_TASK_ID:-0}
A=$((TASK * PER_TASK)); B=$((A + PER_TASK - 1))
W=${TMP:-${TMPDIR:-/tmp}}/bf_equiv_${SLURM_JOB_ID}_$TASK
mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
mapfile -t CFG < <(grep -v '^\s*#' "$CONFIGS" | grep -v '^\s*$')
FIRST_PY=$(echo "${CFG[0]}" | awk '{print $3}')
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONWARNINGS=ignore
echo "task $TASK rows $A-$B on $(hostname -s); $(grep -m1 'model name' /proc/cpuinfo)"

if [ -n "${TRUTH:-}" ]; then
  "${INJECT_PY:-$FIRST_PY}" "$V/equivalence/inject.py" make "$TRUTH" --out "$W/inj" --ids "$A-$B" 2>/dev/null
  IN=$W/inj/batch.csv
  mkdir -p "$OUT/made"; cp "$W/inj/made.jsonl" "$OUT/made/part_$TASK.jsonl"
else
  : "${BATCH:?set BATCH or TRUTH}"
  IN=$W/batch.csv
  # rows A..B in (fil, t) order, as run_batch.py reads them; with STAGE, point fil at node-local copies
  "$FIRST_PY" - "$BATCH" "$IN" "$A" "$B" "${STAGE:-1}" "$W/stage" <<'PY'
import csv, os, shutil, sys
src, dst, a, b, stage, sdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1", sys.argv[6]
rows = sorted(csv.DictReader(open(src)), key=lambda r: (r["fil"], float(r["t"])))[a:b + 1]
if stage:
    os.makedirs(sdir, exist_ok=True)
    for f in sorted({r["fil"] for r in rows}):
        shutil.copy(f, sdir)
    for r in rows:
        r["fil"] = os.path.join(sdir, os.path.basename(r["fil"]))
w = csv.DictWriter(open(dst, "w", newline=""), list(rows[0]) if rows else ["fil"])
w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows" + (", staged" if stage else ""))
PY
fi
[ "$(wc -l < "$IN")" -gt 1 ] || { echo "no rows for task $TASK"; exit 0; }

for line in "${CFG[@]}"; do
  read -r name mode py extra <<< "$line"
  case $mode in
    pipeline) fitdir=$V; legacy=0 ;;
    exact)    fitdir=$V; legacy=1 ;;
    legacy)   fitdir=$V/legacy; legacy=0 ;;
    *) echo "unknown mode $mode for $name" >&2; exit 2 ;;
  esac
  mkdir -p "$OUT/$name" "$W/run_$name/plots"
  (
    cd "$W/run_$name"
    for kv in $extra; do export "$kv"; done
    export BF_FIT_DIR=$fitdir BF_EXACT_LEGACY=$legacy BF_IN=$IN BF_OUT=$OUT/$name/part_$TASK.jsonl
    "$py" -c "import sys, numpy, scipy, burstfit, your; print('$name', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'burstfit', burstfit.__version__, 'your', your.__version__, '$extra')"
    "$py" "$V/run_batch.py" "$SLURM_CPUS_PER_TASK" | tail -1
  )
done
