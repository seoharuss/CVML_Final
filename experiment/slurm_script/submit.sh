#!/usr/bin/env bash
set -euo pipefail

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
experiment_stage="${1:-all}"
if [[ "$experiment_stage" == --help || "$experiment_stage" == -h ]]; then
  echo 'Usage: bash slurm_script/submit.sh [all|assets|smoke] [configs/server.json]'
  exit 0
fi
if [[ "$#" -gt 2 || ! "$experiment_stage" =~ ^(all|assets|smoke)$ ]]; then
  echo 'Usage: bash slurm_script/submit.sh [all|assets|smoke] [configs/server.json]' >&2
  exit 2
fi

source "$experiment_dir/slurm_script/common.sh"
cvml_activate_environment "${CONDA_PREFIX:-}"
experiment_prefix="$CONDA_PREFIX"
experiment_config="${2:-configs/server.json}"
if [[ "$experiment_config" != /* ]]; then
  experiment_config="$experiment_dir/$experiment_config"
fi
if [[ ! -f "$experiment_config" ]]; then
  echo "설정 파일 없음: $experiment_config" >&2
  exit 1
fi
# Slurm opens these files before the batch script starts.
mkdir -p -- "$experiment_dir/slurm_log"

cvml_submit() {
  local cvml_script="$1"
  local cvml_dependency="${2:-}"
  local cvml_options=(--parsable --export=NONE --chdir="$experiment_dir"
    --output="$experiment_dir/slurm_log/%x-%j.out"
    --error="$experiment_dir/slurm_log/%x-%j.err")
  if [[ -n "$cvml_dependency" ]]; then
    cvml_options+=(--dependency="afterok:$cvml_dependency" --kill-on-invalid-dep=yes)
  fi
  local cvml_job_id
  cvml_job_id="$(sbatch "${cvml_options[@]}" "$experiment_dir/slurm_script/$cvml_script" \
    "$experiment_dir" "$experiment_prefix" "$experiment_config")"
  cvml_job_id="${cvml_job_id%%;*}"
  if [[ ! "$cvml_job_id" =~ ^[0-9]+$ ]]; then
    echo "sbatch 응답에서 job ID를 확인할 수 없습니다: $cvml_job_id" >&2
    return 1
  fi
  printf '%s\n' "$cvml_job_id"
}

if [[ "$experiment_stage" == assets || "$experiment_stage" == all ]]; then
  experiment_assets_job="$(cvml_submit prepare_assets.sbatch)"
  printf 'CPU 준비 job: %s\n' "$experiment_assets_job"
fi
if [[ "$experiment_stage" == smoke || "$experiment_stage" == all ]]; then
  experiment_smoke_job="$(cvml_submit smoke_model.sbatch "${experiment_assets_job:-}")"
  printf 'GPU 1장 점검 job: %s\n' "$experiment_smoke_job"
fi
printf 'Slurm 로그: %s/slurm_log/\n' "$experiment_dir"
