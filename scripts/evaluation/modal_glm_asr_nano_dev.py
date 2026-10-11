"""Zero-shot GLM-ASR-Nano evaluation of the official SAPC2 Dev set on Modal.

The model, audio, predictions, and scoring artifacts remain on Modal volumes.
The local command only uploads source code and prints remote results.
"""

import json
from pathlib import Path
import modal

_path = Path(__file__).resolve()
ROOT = _path.parents[2] if _path.parent.name == "evaluation" else _path.parent
app = modal.App("sapc2-glm-asr-nano-dev")
source = modal.Volume.from_name("research-release", create_if_missing=False)
prepared = modal.Volume.from_name("sapc2-prepared", create_if_missing=False)
runs = modal.Volume.from_name("sapc2-training-runs", create_if_missing=False)
model_volume = modal.Volume.from_name("sapc2-glm-asr-nano-model", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1", "transformers==5.16.1", "tokenizers==0.23.2",
        "safetensors==0.8.0", "accelerate==1.14.0", "numpy==2.2.6",
        "librosa==0.11.0", "soundfile==0.13.1", "scipy==1.17.1",
        "huggingface-hub==1.28.0", "torchmetrics==1.8.2",
        "lightning-utilities==0.15.2",
    )
    .apt_install("build-essential", "git")
    .run_commands(
        "git clone https://github.com/usnistgov/SCTK.git /opt/SCTK",
        "git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba",
        "make -C /opt/SCTK config",
        "make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1",
        "make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1",
    )
    .env({"PYTHONPATH": "/app:/app/SAPC-template/utils", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(ROOT / "scripts/evaluation/glm_asr_nano_dev_worker.py", "/app/glm_asr_nano_dev_worker.py")
    .add_local_dir(ROOT / "SAPC-template/utils", "/app/SAPC-template/utils")
)


@app.function(image=image, cpu=4, memory=16384, timeout=7200,
              volumes={"/model": model_volume})
def stage_model():
    """Fetch the public checkpoint into a persistent Modal volume only."""
    from glm_asr_nano_dev_worker import stage_model as worker
    return worker(model_volume.commit)


@app.function(image=image, gpu="A10", cpu=12, memory=65536, timeout=24 * 3600,
              volumes={"/source": source, "/prepared": prepared,
                       "/runs": runs, "/model": model_volume})
def decode(limit: int = 0, batch_size: int = 64, padded_audio_seconds: int = 800):
    """Decode a deterministic sample or all official Dev recordings on A10."""
    from glm_asr_nano_dev_worker import decode as worker
    return worker(runs.commit, limit=limit, batch_size=batch_size,
                  padded_audio_seconds=padded_audio_seconds)


@app.function(image=image, cpu=8, memory=32768, timeout=7200,
              volumes={"/source": source, "/runs": runs})
def score(limit: int = 0):
    """Score complete predictions through the challenge SCTK pipeline."""
    from glm_asr_nano_dev_worker import score as worker
    return worker(runs.commit, limit=limit)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=1,
              volumes={"/runs": runs})
def status(limit: int = 0):
    """Read remote progress or final metrics without copying artifacts locally."""
    folder = Path("/runs/evaluations/glm_asr_nano_2512_zero_shot_dev_v1")
    folder = folder / ("full" if not limit else f"sample_{limit}")
    result = folder / "results.json"
    progress = folder / "status.json"
    path = result if result.exists() else progress
    return json.loads(path.read_text()) if path.exists() else {"state": "not_started"}


@app.function(image=modal.Image.debian_slim(python_version="3.12"), timeout=24 * 3600)
def validate(limit: int = 0, batch_size: int = 64, padded_audio_seconds: int = 800):
    """Keep the entire evaluation running after the local CLI detaches."""
    stage_model.remote()
    decode.remote(limit, batch_size, padded_audio_seconds)
    return score.remote(limit)


@app.local_entrypoint()
def main(action: str = "validate", limit: int = 0, batch_size: int = 64,
         padded_audio_seconds: int = 800):
    """Run validation, or a single stage/decode/score step; print remote JSON."""
    if action == "validate":
        validate.spawn(limit, batch_size, padded_audio_seconds)
        print(json.dumps({"state": "launched", "limit": limit,
                          "batch_size": batch_size,
                          "padded_audio_seconds": padded_audio_seconds,
                          "check": "modal run scripts/evaluation/modal_glm_asr_nano_dev.py --action status"}))
        return
    elif action == "stage":
        result = stage_model.remote()
    elif action == "decode":
        result = decode.remote(limit, batch_size, padded_audio_seconds)
    elif action == "score":
        result = score.remote(limit)
    elif action == "status":
        result = status.remote(limit)
    else:
        raise ValueError(f"Unknown action: {action}")
    print(json.dumps(result, indent=2))
