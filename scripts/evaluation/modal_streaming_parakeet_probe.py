"""CPU streaming Parakeet probes on Modal, with optional LoRA and official Dev sampling."""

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
app = modal.App("sapc2-streaming-parakeet-cpu-probe")
model = modal.Volume.from_name("sapc2-streaming-parakeet-model", create_if_missing=False)
prepared = modal.Volume.from_name("sapc2-prepared", create_if_missing=False)
source = modal.Volume.from_name("research-release", create_if_missing=False)
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.9.1", "transformers==5.16.1",
                         "tokenizers==0.23.2", "safetensors==0.8.0",
                         "peft==0.20.0", "accelerate==1.14.0", "numpy==2.2.6",
                         "librosa==0.11.0", "soundfile==0.13.1",
                         "scipy==1.17.1", "huggingface-hub==1.28.0")
         .env({"PYTHONPATH": "/app", "HF_HUB_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "8"})
         .add_local_file(HERE / 'scripts/evaluation/streaming_parakeet_probe_worker.py',
                         "/app/streaming_parakeet_probe_worker.py"))


@app.function(image=image, cpu=8, memory=16384, timeout=3600,
              volumes={"/stream_model": model, "/prepared": prepared,
                       "/source": source, "/runs": runs})
def probe(adapter: bool = False, official_sample: int = 0, paced: bool = True):
    """Measure CPU streaming Parakeet behavior on Modal with optional LoRA and real-time pacing."""
    from streaming_parakeet_probe_worker import probe as worker
    return worker(adapter, official_sample, paced)


@app.local_entrypoint()
def main(adapter: bool = False, official_sample: int = 0, paced: bool = True):
    """Launch the remote streaming probe and save its result under artifacts/streaming_parakeet."""
    result = probe.remote(adapter, official_sample, paced)
    out = HERE / "artifacts/streaming_parakeet"
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"official_{official_sample}_" if official_sample else ""
    if not paced:
        prefix += "throughput_"
    name = f"{prefix}cpu_adapter_streaming_probe.json" if adapter else f"{prefix}cpu_base_streaming_probe.json"
    (out / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
