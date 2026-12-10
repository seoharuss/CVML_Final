#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
experiment_python="$experiment_dir/.venv/bin/python"
experiment_config="${1:-configs/server.json}"
if [[ ! -x "$experiment_python" ]]; then
  echo '먼저 bash scripts/setup_env.sh python3.11을 실행하세요.' >&2
  exit 1
fi
"$experiment_python" "$experiment_dir/run.py" --config "$experiment_config" doctor --require-cuda
"$experiment_python" "$experiment_dir/run.py" --config "$experiment_config" prepare-data
"$experiment_python" "$experiment_dir/run.py" --config "$experiment_config" prepare-model
"$experiment_python" "$experiment_dir/run.py" --config "$experiment_config" smoke-model --device cuda:0
"$experiment_python" "$experiment_dir/run.py" --config "$experiment_config" export --all
