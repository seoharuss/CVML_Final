#!/bin/bash
#SBATCH --job-name=cvml-experiment
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment
#SBATCH --output=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment/slurm_log/%x-%j.out
#SBATCH --error=/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment/slurm_log/%x-%j.err

set -euo pipefail

# Server paths and experiment configuration.
EXPERIMENT_DIR="/home/nas_main/youngwoo/home/inki/cvml/CVML_Final/experiment"
CONDA_BASE="/home/nas_main/youngwoo/.miniconda3"
CONDA_ENV="r-self2"
CONFIG_PATH="${1:-configs/server.json}"
EXPERIMENT_MODE="full"  # full | pilot (train/val only) | prepare (download + smoke)

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'sbatch slurm_script/submit.sh [configs/server.json]로 제출하세요.' >&2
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

# Activate r-self2 inside the worker, independently of the submission shell.
unset PYTHONPATH VIRTUAL_ENV
# Conda's CUDA activation hooks reference unset variables under bash -u.
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
CONDA_NO_PLUGINS=true conda activate "$CONDA_BASE/envs/$CONDA_ENV"
set -u

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

printf 'Slurm job: %s\nConda: %s\nPython: %s\nConfig: %s\n' \
  "$SLURM_JOB_ID" "$CONDA_PREFIX" "$(command -v python)" "$CONFIG_PATH"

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

# Reuse the prepared datasets and backbone; run-experiment verifies them offline.
python run.py --config "$CONFIG_PATH" setup
python run.py --config "$CONFIG_PATH" doctor --require-cuda
case "$EXPERIMENT_MODE" in
  prepare)
    python run.py --config "$CONFIG_PATH" prepare-data
    python run.py --config "$CONFIG_PATH" prepare-model
    python run.py --config "$CONFIG_PATH" smoke-model --device cuda:0
    ;;
  full)
    python run.py --config "$CONFIG_PATH" run-experiment --device cuda:0
    ;;
  pilot)
    python run.py --config "$CONFIG_PATH" run-experiment --device cuda:0 --pilot
    ;;
  *)
    echo 'EXPERIMENT_MODE는 full, pilot 또는 prepare이어야 합니다.' >&2
    exit 2
    ;;
esac
