#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
bootstrap_python="${1:-python3.11}"
exec "$bootstrap_python" "$experiment_dir/run.py" setup --python "$bootstrap_python"
