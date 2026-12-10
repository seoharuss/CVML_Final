#!/usr/bin/env bash
#SBATCH --job-name=cvml-smoke
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --export=NONE
#SBATCH --output=slurm_log/%x-%j.out
#SBATCH --error=slurm_log/%x-%j.err

set -euo pipefail
source "${1:?submit.sh를 사용하세요.}/slurm_script/common.sh"
cvml_initialize_job "$@"

python run.py --config "$CVML_CONFIG" doctor --require-cuda
python run.py --config "$CVML_CONFIG" smoke-model --device cuda:0
