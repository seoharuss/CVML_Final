#!/usr/bin/env bash
# Sourced by login helpers and closed batch jobs; never changes GPU visibility.

cvml_activate_environment() {
  local cvml_prefix="${1:-}"
  if [[ -z "$cvml_prefix" || "${cvml_prefix##*/}" != r-self2 || ! -x "$cvml_prefix/bin/python" ]]; then
    echo 'conda activate r-self2 후 다시 실행하세요.' >&2
    return 1
  fi
  if [[ "${CONDA_PREFIX:-}" != "$cvml_prefix" || "$(command -v python || true)" != "$cvml_prefix/bin/python" ]]; then
    local cvml_conda_sh="$cvml_prefix/../../etc/profile.d/conda.sh"
    if [[ ! -r "$cvml_conda_sh" ]]; then
      echo "Conda 초기화 파일 없음: $cvml_conda_sh" >&2
      return 1
    fi
    # Conda's CUDA activation hooks reference unset variables under bash -u.
    local cvml_restore_nounset="" cvml_activation_status=0
    if [[ "$-" == *u* ]]; then
      cvml_restore_nounset=1
      set +u
    fi
    source "$cvml_conda_sh" || cvml_activation_status="$?"
    if [[ "$cvml_activation_status" -eq 0 ]]; then
      conda activate "$cvml_prefix" || cvml_activation_status="$?"
    fi
    if [[ -n "$cvml_restore_nounset" ]]; then
      set -u
    fi
    if [[ "$cvml_activation_status" -ne 0 ]]; then
      return "$cvml_activation_status"
    fi
  fi
  export PYTHONUNBUFFERED=1
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_PER_GPU:-1}}"
  export MKL_NUM_THREADS="$OMP_NUM_THREADS"
  export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
}

cvml_export_on_exit() {
  local cvml_status="$?"
  trap - EXIT
  if ! python "$CVML_EXPERIMENT_DIR/run.py" --config "$CVML_CONFIG" export --all; then
    echo '내보내기에 실패했습니다. runs/와 slurm_log/에서 원본 기록을 확인하세요.' >&2
    if [[ "$cvml_status" -eq 0 ]]; then
      cvml_status=1
    fi
  fi
  exit "$cvml_status"
}

cvml_initialize_job() {
  CVML_EXPERIMENT_DIR="${1:?submit.sh를 사용해 experiment 경로를 전달하세요.}"
  CVML_CONFIG="${3:-configs/server.json}"
  cvml_activate_environment "${2:?r-self2 Conda 경로가 필요합니다.}"
  cd -- "$CVML_EXPERIMENT_DIR"
  printf 'Slurm job: %s\nConda: %s\nPython: %s\nConfig: %s\n' \
    "${SLURM_JOB_ID:-unknown}" "$CONDA_PREFIX" "$(command -v python)" "$CVML_CONFIG"
  trap cvml_export_on_exit EXIT
}
