#!/bin/bash
#SBATCH --job-name=cvml-convergence
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment
#SBATCH --output=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment/slurm_log/%x-%j.out
#SBATCH --error=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment/slurm_log/%x-%j.err

set -euo pipefail

EXPERIMENT_DIR="/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment"
CONDA_BASE="/home/nas_main/youngwoo/.miniconda3"
CONDA_ENV="r-self2"
CONFIG_PATH="${1:-configs/server.json}"
REFERENCE_RUN="20261211T041419583389Z_run-experiment_67c385"
HISTORY_RUN="20261211T053051266737Z_check-convergence_06848c"
ITERATION_LIMITS=(2000 4000)  # One bounded extension; no automatic further submissions.
# Final test requires all 18 selected heads to pass these train/val-only checks.
OBJECTIVE_RTOL=0.001
OBJECTIVE_ATOL=1e-7
VALIDATION_ATOL=0.001  # 0.1 percentage point in the original/background macro mean.
PROJECTED_GRADIENT_TOL=1e-5

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'sbatch slurm_script/submit_convergence.sh [configs/server.json]로 제출하세요.' >&2
  exit 2
fi
if [[ "$#" -gt 1 ]]; then
  echo '설정 파일 경로 하나만 전달하세요.' >&2
  exit 2
fi

cd -- "$EXPERIMENT_DIR"
if [[ "$CONFIG_PATH" != /* ]]; then
  CONFIG_PATH="$EXPERIMENT_DIR/$CONFIG_PATH"
fi
if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "설정 파일 없음: $CONFIG_PATH" >&2
  exit 1
fi

unset PYTHONPATH VIRTUAL_ENV
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
CONDA_NO_PLUGINS=true conda activate "$CONDA_BASE/envs/$CONDA_ENV"
set -u

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

printf 'Slurm job: %s\nConda: %s\nReference: %s\nHistory: %s\nIteration limits: %s\n' \
  "$SLURM_JOB_ID" "$CONDA_PREFIX" "$REFERENCE_RUN" "$HISTORY_RUN" "${ITERATION_LIMITS[*]}"

export_results() {
  local status="$?"
  trap - EXIT
  if ! python run.py --config "$CONFIG_PATH" export --all; then
    echo '내보내기 실패: runs/와 slurm_log/에서 원본 기록을 확인하세요.' >&2
    if [[ "$status" -eq 0 ]]; then
      status=1
    fi
  fi
  exit "$status"
}
trap export_results EXIT
trap 'exit 143' TERM

python run.py --config "$CONFIG_PATH" setup
python run.py --config "$CONFIG_PATH" doctor --require-cuda
# Reuse features; access test only after the train/val stability decision and head lock.
python run.py --config "$CONFIG_PATH" check-convergence --device cuda:0 \
  --reference-run "$REFERENCE_RUN" --history-run "$HISTORY_RUN" \
  --iteration-limits "${ITERATION_LIMITS[@]}" --finalize-test \
  --objective-rtol "$OBJECTIVE_RTOL" --objective-atol "$OBJECTIVE_ATOL" \
  --validation-atol "$VALIDATION_ATOL" --projected-gradient-tol "$PROJECTED_GRADIENT_TOL"
