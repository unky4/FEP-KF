#!/usr/bin/env bash
# fMRI statistics after preprocessing: first level (4 models; raw and z-scored parametric signals)
# for all subjects PAR at a time, second level per model, Slotnick cluster thresholds
# (voxel p < 0.05, k >= 141; and p < 0.01, k >= 124) and AAL3 labels. Needs spm-python (SPM25).
# The reported analysis is the z-scored one (second_level_z).
#   Usage: scripts/run_fmri_glms.sh [PAR=4]
set -euo pipefail

PAR=${1:-4}
R="${FEP_RESULTS:-results}/fmri"
LOG="$R/logs"
mkdir -p "$LOG"
export LOG
MODELS="pe win ev unc"

log() { echo "[$(date "+%F %T")] $*" >> "$LOG/progress.log"; }

IDS=$(cut -d, -f1 "$R/regressors.csv" | tail -n +2 | sort -u)
for i in $IDS; do
  echo "fep-kf fmri-first-level --id $i > \"\$LOG/first_$i.log\" 2>&1"
  echo "fep-kf fmri-first-level --id $i --z > \"\$LOG/firstz_$i.log\" 2>&1"
done | xargs -P "$PAR" -I{} bash -c "{}"
log "first levels done"

for m in $MODELS; do
  fep-kf fmri-second-level --model "$m" > "$LOG/second_$m.log" 2>&1
  fep-kf fmri-second-level --model "$m" --z > "$LOG/secondz_$m.log" 2>&1
done
log "second levels done"

for Z in "" "--z"; do
  # shellcheck disable=SC2086  # $Z is intentionally unquoted (empty or a flag)
  fep-kf fmri-threshold --k 141 --p 0.05 $Z > "$LOG/thr_p05$Z.log" 2>&1
  fep-kf fmri-label $Z > "$LOG/label_p05$Z.log" 2>&1
  fep-kf fmri-threshold --k 124 --p 0.01 --tag _p01 $Z > "$LOG/thr_p01$Z.log" 2>&1
  fep-kf fmri-label --tag _p01 $Z > "$LOG/label_p01$Z.log" 2>&1
done
log "all done"
