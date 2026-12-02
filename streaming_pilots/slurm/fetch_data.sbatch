#!/bin/bash
#SBATCH --job-name=asr_fetch
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/%j_fetch_data.out
#SBATCH --error=results/slurm/%j_fetch_data.err
# CPU-only download of LibriSpeech (OpenSLR) and ungated ESB test splits into data/.
# Usage: sbatch slurm/fetch_data.sbatch [libri_eval,libri_train100,esb]
source slurm/common.sh
record_job fetch_data "$@"
wait_for_env
WHAT="${1:-libri_eval,libri_train100,esb}"
[[ "$WHAT" =~ ^[a-z0-9_,]+$ ]] || { echo "ERROR: bad step list"; exit 2; }
"$ENV_DIR/bin/python" -m pilots.fetch_external --data data --what "$WHAT"
du -sh data/external data/*.jsonl 2>/dev/null | tail -20
echo FETCH_EXIT_OK
