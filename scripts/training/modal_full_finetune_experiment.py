"""Bounded full-parameter follow-up from the merged Parakeet Ultra checkpoint."""

# Local workflows live in purpose-specific folders; Modal uploads helpers flat under /app.
import sys as _sys
from pathlib import Path as _Path

_source_root = _Path(__file__).resolve().parent.parent
if (_source_root / "_bootstrap.py").is_file() and _source_root.name == "scripts":
    _sys.path.insert(0, str(_source_root))
    from _bootstrap import configure_local_imports as _configure_local_imports
    _PROJECT_ROOT = _configure_local_imports()
else:
    _PROJECT_ROOT = _Path(__file__).resolve().parent

from pathlib import Path
import json
import modal

HERE = _PROJECT_ROOT
app = modal.App("sapc2-parakeet-full-followup")
model_volume = modal.Volume.from_name("sapc2-parakeet-merged-step4600", create_if_missing=False)
prepared = modal.Volume.from_name("sapc2-prepared", create_if_missing=False)
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.9.1", "transformers==5.16.1",
                         "tokenizers==0.23.2", "safetensors==0.8.0",
                         "peft==0.20.0", "accelerate==1.14.0", "numpy==2.2.6",
                         "librosa==0.11.0", "soundfile==0.13.1",
                         "scipy==1.17.1", "huggingface-hub==1.28.0")
         .env({"PYTHONPATH": "/app:/app/SAPC-template/utils", "HF_HUB_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "8"})
         .add_local_file(HERE / 'scripts/training/parakeet_full_followup_worker.py', "/app/parakeet_full_followup_worker.py")
         .add_local_file(HERE / 'scripts/training/finetune_parakeet.py', "/app/finetune_parakeet.py")
         .add_local_file(HERE / 'scripts/training/full_finetune_parakeet.py', "/app/full_finetune_parakeet.py")
         .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', "/app/quick_dev_eval.py")
         .add_local_dir(HERE / "SAPC-template/utils", "/app/SAPC-template/utils"))


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, timeout=4*3600,
              volumes={"/merged": model_volume, "/prepared": prepared, "/runs": runs})
def train(steps: int = 300, smoke: bool = False):
    """Fine-tune the merged Parakeet model on L40S with periodic evaluation and committed checkpoints."""
    from parakeet_full_followup_worker import train as worker
    return worker(runs.commit, steps=steps, smoke=smoke)


@app.local_entrypoint()
def main(steps: int = 300, smoke: bool = False):
    """Run a full-finetuning smoke or requested update count and save the followup result."""
    result = train.remote(steps=steps, smoke=smoke)
    folder = HERE / "artifacts/parakeet_full_followup"
    folder.mkdir(parents=True, exist_ok=True)
    name = "smoke_result.json" if smoke else "result.json"
    (folder / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
