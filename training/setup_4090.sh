#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${1:-all}"
case "$STAGE" in all|env|torch|deps|mmcv|check) ;; *) echo 'Usage: bash setup_4090.sh [all|env|torch|deps|mmcv|check]'; exit 2;; esac
unset UV_NO_CACHE
export UV_CACHE_DIR="${SNAG_UV_CACHE_DIR:-/workspace/.cache/uv}"
mkdir -p "$UV_CACHE_DIR"
PY="$PWD/.venv/bin/python"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export TORCH_CUDA_ARCH_LIST=8.9 MMCV_WITH_OPS=1 MAX_JOBS="${MAX_JOBS:-4}"
if [[ "$STAGE" == all || "$STAGE" == mmcv ]]; then
  test -x "$CUDA_HOME/bin/nvcc" || { echo 'CUDA development toolkit 12.8 required'; exit 1; }
  "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12.8' || { echo 'Use a CUDA 12.8 development image for this pinned build'; exit 1; }
fi
command -v uv >/dev/null || python -m pip install --index-url https://pypi.org/simple uv
setup_env() {
  if [[ ! -x "$PY" ]]; then
    uv python install 3.11
    uv venv --python 3.11 .venv
  else
    "$PY" -c 'import sys; assert sys.version_info[:2]==(3,11), "Existing environment must use Python3.11"'
  fi
}
setup_torch() { "$PY" install_torch.py; }
setup_deps() { uv pip install --python "$PY" --default-index https://pypi.org/simple -r requirements.txt; }
setup_mmcv() {
  if "$PY" -c 'import importlib.metadata as m; assert m.version("mmcv")=="2.1.0"' 2>/dev/null && "$PY" preflight.py >/dev/null 2>&1; then
    echo 'MMCV2.1.0 CUDA forward/backward passes on RTX 4090.'
  else
    uv pip uninstall --python "$PY" mmcv 2>/dev/null || true
    uv pip install --python "$PY" --default-index https://pypi.org/simple wheel packaging psutil
    uv pip install --python "$PY" --default-index https://pypi.org/simple --no-build-isolation --no-binary mmcv 'mmcv==2.1.0'
  fi
}
setup_check() {
  "$PY" -m ipykernel install --user --name snag4090 --display-name 'SNAG 4090'
  CUDA_VISIBLE_DEVICES=0 "$PY" preflight.py
  uv pip check --python "$PY"
  mkdir -p setup_logs
  uv pip freeze --python "$PY" > setup_logs/installed_packages.txt
}
if [[ "$STAGE" == all ]]; then
  for part in env torch deps mmcv check; do echo "=== Setup stage: $part ==="; "setup_$part"; done
else
  if [[ "$STAGE" != env && ! -x "$PY" ]]; then echo 'Run env stage first'; exit 1; fi
  "setup_$STAGE"
fi
