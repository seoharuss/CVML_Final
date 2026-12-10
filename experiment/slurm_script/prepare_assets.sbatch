#!/usr/bin/env bash
#SBATCH --job-name=cvml-assets
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=slurm_log/%x-%j.out
#SBATCH --error=slurm_log/%x-%j.err

set -euo pipefail
source "${1:?submit.sh를 사용하세요.}/slurm_script/common.sh"
cvml_initialize_job "$@"

python run.py --config "$CVML_CONFIG" setup
python run.py --config "$CVML_CONFIG" prepare-data
python run.py --config "$CVML_CONFIG" prepare-model
