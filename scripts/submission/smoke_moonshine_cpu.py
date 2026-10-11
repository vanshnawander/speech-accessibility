"""Exercise both packaged Moonshine streaming models in spawned CPU workers."""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys
import wave


def check_worker(task):
    """Decode real chunks, a short final window, and a crossed segment boundary."""
    package, audio_path = task
    # Ingestion imports NumPy before the submission, so exercise that ordering.
    import numpy as np
    specification = importlib.util.spec_from_file_location(
        "sapc_" + Path(package).name, Path(package) / "model.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    Model = module.Model
    import torch

    if torch.__version__ != "2.9.1+cpu" or torch.version.cuda is not None:
        raise RuntimeError(f"Expected CPU-only torch, got {torch.__version__}")
    with wave.open(audio_path, "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Smoke audio must be 16 kHz mono PCM16")
        audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if len(audio) <= 32000:
        raise ValueError("Smoke audio must exceed the two-second partial interval")
    model = Model()
    if next(model._model.parameters()).device.type != "cpu":
        raise RuntimeError("Model must stay on CPU")
    partials = []
    model.set_partial_callback(partials.append)
    for start in range(0, len(audio), 1600):
        if not isinstance(model.accept_chunk(audio[start:start + 1600]), str):
            raise TypeError("Chunk result must be text")
    final = model.input_finished()
    if not final or not partials or model.input_finished() != final:
        raise RuntimeError("Expected nonempty callbacks and an idempotent final transcript")
    model.reset()
    if model.input_finished() != "" or model.accept_chunk(np.empty(0, dtype=np.float32)) != "":
        raise RuntimeError("Reset/empty stream retained transcript state")
    model.accept_chunk(audio[:8000])
    short_final = model.input_finished()
    if not isinstance(short_final, str):
        raise TypeError("Short final result must be text")
    model.reset()
    model.accept_chunk(np.resize(audio, 21 * 16000 + 800))
    boundary_final = model.input_finished()
    if not boundary_final or model.input_finished() != boundary_final:
        raise RuntimeError("Window-boundary decoding failed")
    return {"selection": Path(package).name, "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu", "audio_samples": len(audio), "final": final,
            "partials": partials, "short_final": short_final,
            "boundary_final": boundary_final, "passed": True}


def main():
    """Run the real chunk-generation path for both selected checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    tasks = [(str(args.packages / f"submission_{selection}"), str(args.audio))
             for selection in ("best_wer_step005500", "best_cer_step006500")]
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        results = pool.map(check_worker, tasks)
    print("SAPC_STREAMING_SMOKE=" + json.dumps(results, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
