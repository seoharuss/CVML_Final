#!/bin/bash
#SBATCH --job-name=cvml-final-test
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment
#SBATCH --output=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment/slurm_log/%x-%j.out
#SBATCH --error=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment/slurm_log/%x-%j.err

set -euo pipefail

EXPERIMENT_DIR="/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment"
CONDA_BASE="/home/nas_main/youngwoo/.miniconda3"
CONDA_ENV="r-self2"
CONFIG_PATH="${1:-configs/server.json}"
HEAD_SOURCE_RUN="20261211T065558576360Z_check-convergence_d7ba36"
HEAD_BUDGET=4000
QUALITATIVE_PER_CLASS=1
QUALITATIVE_DISAGREEMENTS=3

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'sbatch slurm_script/submit_final_evaluation.sh [configs/server.json]로 제출하세요.' >&2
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

printf 'Slurm job: %s\nConda: %s\nSaved head source: %s\nHead budget: %s\n' \
  "$SLURM_JOB_ID" "$CONDA_PREFIX" "$HEAD_SOURCE_RUN" "$HEAD_BUDGET"

export_results() {
  local status="$?"
  trap - EXIT
  # Package only this job; source convergence evidence and frozen heads are copied into its run.
  if ! python run.py --config "$CONFIG_PATH" export --job-id "$SLURM_JOB_ID"; then
    echo '내보내기 실패: runs/와 slurm_log/에서 원본 기록을 확인하세요.' >&2
    if [[ "$status" -eq 0 ]]; then status=1; fi
  fi
  exit "$status"
}
trap export_results EXIT
trap 'exit 143' TERM

python run.py --config "$CONFIG_PATH" setup
python run.py --config "$CONFIG_PATH" doctor --require-cuda
# Explicit acceptance requested by the user; no fitting, tuning, or DINO extraction.
python run.py --config "$CONFIG_PATH" evaluate-frozen --device cuda:0 \
  --source-run "$HEAD_SOURCE_RUN" --head-budget "$HEAD_BUDGET" \
  --accept-unresolved-convergence --qualitative-per-class "$QUALITATIVE_PER_CLASS" \
  --qualitative-disagreements "$QUALITATIVE_DISAGREEMENTS"
