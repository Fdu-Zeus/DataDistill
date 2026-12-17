set -euo pipefail
cd "$(dirname "$0")/.."
.bootstrap/bin/uv pip check --python .runtime/bin/python
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME="$PWD/cache/hf" TRITON_CACHE_DIR="$PWD/cache/triton"
timeout 120 .runtime/bin/python -B scripts/check_trl.py
