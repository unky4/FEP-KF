#!/usr/bin/env bash
# Preprocess every fMRI subject that is not done yet, PAR at a time. Needs spm-python (SPM25).
#   Usage: scripts/run_fmri_preprocess.sh [PAR=4]
#
# Subject list: the IDs in fmri/regressors.csv (run `fep-kf fmri-regressors` first).
# Per-subject options (--flipz, --com, --prealign) are read from configs/fmri_preprocess_overrides.tsv
# (local, not tracked; see configs/README.md).
# To redo a subject with new options, delete its folder under fmri/preproc/ and run again.
set -euo pipefail

PAR=${1:-4}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
R="${FEP_RESULTS:-results}/fmri"
LOG="$R/logs"
OVERRIDES="$ROOT/configs/fmri_preprocess_overrides.tsv"
mkdir -p "$LOG"
export LOG OVERRIDES

for i in $(cut -d, -f1 "$R/regressors.csv" | tail -n +2 | sort -u); do
  [ -f "$R/preproc/$i/swr$i.nii" ] || echo "$i"
done | xargs -P "$PAR" -I{} bash -c '
  opts=$(awk -v id={} '"'"'$1 == id { $1 = ""; print }'"'"' "$OVERRIDES" 2>/dev/null || true)
  fep-kf fmri-preprocess --id {} $opts > "$LOG/preproc_{}.log" 2>&1 && rc=0 || rc=$?
  echo "[$(date "+%F %T")] preproc {} $opts exit=$rc" >> "$LOG/progress.log"'
