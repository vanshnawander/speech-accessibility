"""Run resumable full-weight Moonshine Streaming Medium training on Modal."""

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
app = modal.App("sapc2-moonshine-streaming-full-finetune")
moonshine = modal.Volume.from_name("sapc2-moonshine-streaming-med", create_if_missing=False)
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
prepared = modal.Volume.from_name("sapc2-prepared", create_if_missing=False)
source = modal.Volume.from_name("research-release", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.9.1", "transformers==5.16.1",
                         "tokenizers==0.23.2", "safetensors==0.8.0",
                         "accelerate==1.14.0", "numpy==2.2.6", "librosa==0.11.0",
                         "soundfile==0.13.1", "scipy==1.17.1",
                         "huggingface-hub==1.28.0")
         .env({"PYTHONPATH": "/app:/app/SAPC-template/utils", "HF_HUB_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "12"})
         .add_local_file(HERE / 'scripts/training/moonshine_streaming_train_worker.py',
                         "/app/moonshine_streaming_train_worker.py")
         .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', "/app/quick_dev_eval.py")
         .add_local_dir(HERE / "SAPC-template/utils", "/app/SAPC-template/utils"))


@app.function(image=image, gpu="L40S", cpu=12, memory=65536, timeout=24 * 3600,
              volumes={"/moonshine": moonshine, "/runs": runs,
                       "/prepared": prepared, "/source": source})
def train(smoke: bool = False, max_updates: int = 10000,
          batch_size: int = 8, accumulation: int = 4):
    """Run or resume Moonshine full training on L40S with the requested batch and accumulation settings."""
    from moonshine_streaming_train_worker import train as worker
    return worker(runs.commit, smoke=smoke, max_updates=max_updates,
                  batch_size=batch_size, accumulation=accumulation)


@app.local_entrypoint()
def main(smoke: bool = False, max_updates: int = 10000,
         batch_size: int = 8, accumulation: int = 4):
    """Launch Moonshine training or a smoke test and save the returned run report."""
    result = train.remote(smoke, max_updates, batch_size, accumulation)
    output = HERE / "artifacts/moonshine_streaming"
    output.mkdir(parents=True, exist_ok=True)
    name = f"smoke_b{batch_size}_a{accumulation}_result.json" if smoke else "result.json"
    (output / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
