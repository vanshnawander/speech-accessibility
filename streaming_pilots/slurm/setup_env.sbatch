#!/bin/bash
#SBATCH --job-name=asr_env
#SBATCH --partition=u22
#SBATCH --account=research
#SBATCH --qos=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm/%j_setup_env.out
#SBATCH --error=results/slurm/%j_setup_env.err
# Builds .venv with torch (CUDA 12.4) and NeMo ASR. CPU-only: the group GPU allowance
# (AssocGrpGRES) must not block installation; GPU checks run in the pilot jobs.
source slurm/common.sh
record_job setup_env
[[ -x "$ENV_DIR/bin/python" ]] || python3 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install -q --upgrade pip
"$ENV_DIR/bin/python" -m pip install -q "torch==2.6.*" "torchaudio==2.6.*" --index-url https://download.pytorch.org/whl/cu124
"$ENV_DIR/bin/python" -m pip install -q "nemo_toolkit[asr]" rapidfuzz soundfile
# numba JIT-compiles NeMo's RNN-T loss. Without a matching NVVM it picked CUDA 12.9 PTX
# (version 8.8), which the Ada GTX 1080 Ti driver rejects (supports 8.7). Pin CUDA 12.4's.
"$ENV_DIR/bin/python" -m pip install -q "nvidia-cuda-nvcc-cu12==12.4.*"
"$ENV_DIR/bin/python" -m pip freeze | sort > "results/slurm/${SLURM_JOB_ID}_requirements.lock.txt"
"$ENV_DIR/bin/python" - <<'PY'
import json, torch, nemo
import nemo.collections.asr  # import check for the ASR collection
print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'nemo': nemo.__version__}))
PY
echo ENV_SETUP_OK
