"""SAPC2 Track 1 interface for the merged step-4600 Parakeet Ultra model."""
from __future__ import annotations

import os
import sys
import wave
from pathlib import Path


def _prefer_submission_venv():
    """Prefer the isolated dependency environment installed by setup.sh when it is available."""
    root = Path("/opt/sapc_ultra_venv/lib")
    if root.is_dir():
        sites = sorted(root.glob("python*/site-packages"))
        if len(sites) != 1:
            raise RuntimeError(f"Expected one submission virtualenv, found {sites}")
        sys.path.insert(0, str(sites[0]))


_prefer_submission_venv()

import numpy as np
import torch
from transformers import (ParakeetFeatureExtractor, ParakeetForTDT,
                          ParakeetProcessor, ParakeetTokenizer)


class Model:
    """Competition Track 1 adapter: load model weights once and return one transcript per WAV path."""
    def __init__(self):
        """Load the packaged Parakeet checkpoint and processor on a CUDA GPU with BF16 support."""
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Track 1 needs a CUDA GPU with bfloat16 support")
        folder = Path(os.environ.get("SAPC_MERGED_MODEL_DIR",
                                     Path(__file__).resolve().parent / "base_model"))
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        self.model = ParakeetForTDT.from_pretrained(
            str(folder), local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
        self.model.generation_config.decoder_start_token_id = self.model.config.blank_token_id
        self.processor = ParakeetProcessor(
            feature_extractor=ParakeetFeatureExtractor(feature_size=128),
            tokenizer=ParakeetTokenizer.from_pretrained(str(folder), local_files_only=True))
        self.suppress_tokens = list(range(
            self.model.config.vocab_size,
            self.model.config.vocab_size + len(self.model.config.durations)))

    def predict(self, wav_path: str) -> str:
        """Decode a 16 kHz mono PCM16 WAV into a final transcript using the packaged weights."""
        with wave.open(wav_path, "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Expected 16 kHz mono PCM16: {wav_path}")
            frames = stream.getnframes()
            samples = np.frombuffer(stream.readframes(frames), dtype="<i2")
        if len(samples) != frames:
            raise ValueError(f"Truncated WAV: {wav_path}")
        waveform = samples.astype(np.float32) / 32768.0
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors="pt")
        inputs = inputs.to("cuda").to(dtype=torch.bfloat16)
        with torch.inference_mode():
            output = self.model.generate(**inputs, suppress_tokens=self.suppress_tokens)
        return self.processor.decode(output.sequences[0], skip_special_tokens=True).strip()
