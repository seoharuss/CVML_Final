#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$experiment_dir/slurm_script/submit.sh" all "${1:-configs/server.json}"
