"""Parallel Modal L40S evaluation of both selected Moonshine checkpoints."""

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

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import modal

HERE = _PROJECT_ROOT
app = modal.App("sapc2-moonshine-selected-full-dev")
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
         .add_local_file(HERE / 'scripts/evaluation/moonshine_full_dev_modal_worker.py',
                         "/app/moonshine_full_dev_modal_worker.py")
         .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', "/app/quick_dev_eval.py")
         .add_local_dir(HERE / "SAPC-template/utils", "/app/SAPC-template/utils"))


@app.function(image=image, gpu="L40S", cpu=12, memory=65536, timeout=24 * 3600,
              volumes={"/runs": runs, "/prepared": prepared, "/source": source})
def evaluate(step: int, smoke: bool = False):
    """Run one selected Moonshine checkpoint on L40S and commit resumable Dev segment predictions."""
    from moonshine_full_dev_modal_worker import evaluate as worker
    return worker(step, runs.commit, smoke)


@app.local_entrypoint()
def main(smoke: bool = False, step: int = 0):
    """Evaluate step 5500, step 6500, or both concurrently, and save their returned local reports."""
    if step:
        if step not in (5500, 6500):
            raise ValueError("step must be 5500 or 6500")
        results = {step: evaluate.remote(step, smoke)}
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {selected: pool.submit(evaluate.remote, selected, smoke)
                       for selected in (5500, 6500)}
            results = {selected: futures[selected].result() for selected in (5500, 6500)}
    target = HERE / "artifacts/moonshine_streaming"
    target.mkdir(parents=True, exist_ok=True)
    name = (f"full_dev_{'smoke_' if smoke else ''}step{step:06d}.json" if step else
            "full_dev_smoke_results.json" if smoke else "full_dev_results.json")
    (target / name).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
