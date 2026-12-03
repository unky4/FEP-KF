#!/usr/bin/env bash
# Parameter recovery of the main fit: N synthetic datasets, PAR refits at a time (4 chains each).
#   Usage: scripts/run_recovery.sh [N=25] [PAR=5]
# Then: fep-kf recovery-summary
set -euo pipefail

N=${1:-25}
PAR=${2:-5}
LOG="${FEP_RESULTS:-results}/model/logs/recovery"
mkdir -p "$LOG"
export LOG N

seq 0 $((N - 1)) | xargs -P "$PAR" -I{} bash -c '
  echo "[$(date "+%F %T")] START {}" >> "$LOG/progress.log"
  fep-kf recover --idx {} --num-datasets "$N" > "$LOG/dataset_{}.log" 2>&1 && rc=0 || rc=$?
  echo "[$(date "+%F %T")] END {} exit=$rc" >> "$LOG/progress.log"'
