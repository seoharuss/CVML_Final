#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Slurm opens its log files before the batch script starts.
mkdir -p -- "$experiment_dir/slurm_log"
exec sbatch "$experiment_dir/slurm_script/submit.sh" "${1:-configs/server.json}"
