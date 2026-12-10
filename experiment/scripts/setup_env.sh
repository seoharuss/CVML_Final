#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_PREFIX##*/}" != r-self2 ]]; then
  echo 'conda activate r-self2 후 다시 실행하세요.' >&2
  exit 1
fi
exec "$CONDA_PREFIX/bin/python" "$experiment_dir/run.py" --config "${1:-configs/server.json}" setup
