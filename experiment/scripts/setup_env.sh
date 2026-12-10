#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$experiment_dir/slurm_script/common.sh"
cvml_activate_environment "${CONDA_PREFIX:-}"
exec python "$experiment_dir/run.py" --config "${1:-configs/server.json}" setup
