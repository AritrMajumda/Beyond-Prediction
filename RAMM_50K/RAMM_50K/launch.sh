#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export RAMM_HOME=/workspace/RAMM OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 RAMM_THREADS=4 NUMBA_NUM_THREADS=4 MPLBACKEND=Agg PYTHONUNBUFFERED=1
exec 9>"$RAMM_HOME/replay_logs/replay.lock"
flock -n 9 || { echo "Another replay holds the lock";exit 1; }
rclone listremotes | grep -Fx gdrive:
mins="${1:-165}"
[[ "$mins" =~ ^[1-9][0-9]*$ ]] || exit 2
export DEADLINE=$(( $(date +%s) + 60*mins ))
trap 'echo "Process ended. Check the log. The rental is still billable."' EXIT
timeout --kill-after=15s "${mins}m" python -u run50.py
