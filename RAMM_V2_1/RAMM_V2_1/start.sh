#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export RAMM_HOME="${RAMM_HOME:-/workspace/RAMM}" PYTHONUNBUFFERED=1
mkdir -p "$RAMM_HOME/replay_logs"
exec 9>"$RAMM_HOME/replay_logs/replay.lock"
flock -n 9 || { echo "Another replay is active"; exit 1; }
mode=${1:-all}
case "$mode" in all|sample|lstm|tree|report|check) ;; *) echo "Unknown mode"; exit 1;; esac
rclone listremotes | grep -Fx 'gdrive:' || { echo 'Configure gdrive: with rclone config'; exit 1; }
python - "$mode" <<'PY'
import sys,importlib.util,subprocess
if not __debug__:raise RuntimeError('Unset PYTHONOPTIMIZE')
if sys.argv[1]!='report':
    import torch
    assert torch.cuda.device_count()==2, 'Select two visible GPUs and a CUDA PyTorch image'
    print(torch.__version__,[torch.cuda.get_device_name(i) for i in range(2)])
missing=[p for p in ['numpy','pandas','pyarrow','lightgbm','numba','matplotlib','IPython'] if not importlib.util.find_spec(p)]
if missing:subprocess.run([sys.executable,'-m','pip','install',*missing],check=True)
PY
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=5 RAMM_THREADS=5 NUMBA_NUM_THREADS=4 MPLBACKEND=Agg
if [[ "$mode" != report ]]; then
 python selftest.py --jit
 python fetch.py "$mode"
fi
python run.py "$mode"
